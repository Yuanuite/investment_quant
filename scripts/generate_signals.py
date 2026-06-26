"""月度交易清单生成器。

从因子数据和信号文件读取最新信号，按 alpha_score 排序取前 N 名，
等权配置目标组合，与当前持仓对比生成买入/卖出/持有/调整指令，
输出 Markdown 格式的调仓清单。

Usage:
    python scripts/generate_signals.py                     # dry-run 预览
    python scripts/generate_signals.py --execute           # 写入文件
    python scripts/generate_signals.py --top-n 15          # 15 只持仓
    python scripts/generate_signals.py --current holdings.json  # 带当前持仓
    python scripts/generate_signals.py --month 2025-06     # 指定月份
    python scripts/generate_signals.py --capital 2000000   # 指定总资产
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOP_N = 10
DEFAULT_CAPITAL = 1_000_000.0
WEIGHT_TOLERANCE = 0.005  # 权重偏差 < 0.5% 视为无需调整


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="生成月度交易清单 — 信号排名 + 等权组合 + 持仓对比"
    )
    p.add_argument(
        "--top-n", type=int, default=DEFAULT_TOP_N,
        help=f"目标持仓数量 (default: {DEFAULT_TOP_N})",
    )
    p.add_argument(
        "--month", type=str, default=None,
        help="目标月份 YYYY-MM (default: 信号数据中最新的月份)",
    )
    p.add_argument(
        "--current", type=str, default=None,
        help=(
            "当前持仓 JSON 文件路径，"
            "格式: {\"SYMBOL\": {\"shares\": N, \"avg_cost\": P}, ...}"
        ),
    )
    p.add_argument(
        "--capital", type=float, default=None,
        help="组合总资产 (default: 从当前持仓和最新价计算，或 100 万)",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="输出路径 (default: outputs/signals/YYYY-MM_trade_checklist.md)",
    )
    p.add_argument(
        "--signal-path", type=str, default=None,
        help="信号文件路径 (default: data/signals/all.jsonl)",
    )
    p.add_argument(
        "--data-dir", type=str, default=cfg.data_dir,
        help="数据根目录 (default: 来自 config)",
    )
    p.add_argument(
        "--dry-run", action="store_true", default=True,
        help="仅预览，不写文件 (default)",
    )
    p.add_argument(
        "--execute", dest="dry_run", action="store_false",
        help="实际写入文件",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_signals(path: Path) -> list[dict[str, Any]]:
    """从 JSONL 读取信号，返回原始 dict 列表。"""
    if not path.exists():
        logger.error("信号文件不存在: %s", path)
        sys.exit(1)
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        logger.warning("信号文件为空: %s", path)
        return []
    logger.info("加载 %d 条信号: %s", len(rows), path)
    return rows


def load_current_portfolio(path: str | None) -> dict[str, dict[str, float]]:
    """加载当前持仓，格式 {symbol: {shares, avg_cost}}。无文件时返回空。"""
    if path is None:
        logger.info("未提供当前持仓，假设空仓")
        return {}
    fp = Path(path)
    if not fp.exists():
        logger.warning("持仓文件 %s 不存在，假设空仓", fp)
        return {}
    with open(fp) as f:
        data = json.load(f)
    logger.info("加载 %d 个持仓: %s", len(data), fp)
    return data


def load_prices(symbols: list[str], factor_dir: Path) -> dict[str, float]:
    """从因子文件中读取每个标的最新收盘价。"""
    prices: dict[str, float] = {}
    for sym in symbols:
        fpath = factor_dir / f"{sym.replace('.', '_')}.jsonl"
        if not fpath.exists():
            logger.warning("因子文件不存在: %s", fpath)
            continue
        with open(fpath) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if rows:
            prices[sym] = float(rows[-1]["close"])
    logger.info("获取 %d/%d 个标的价格", len(prices), len(symbols))
    return prices


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------

def detect_month(signals: list[dict]) -> str:
    """从信号数据中自动检测最新月份。"""
    months = sorted({s["timestamp"][:7] for s in signals if "timestamp" in s})
    if not months:
        logger.error("信号数据中无有效 timestamp")
        sys.exit(1)
    latest = months[-1]
    logger.info("自动检测月份: %s", latest)
    return latest


def rank_symbols(
    signals: list[dict], target_month: str, top_n: int
) -> tuple[list[str], dict[str, str]]:
    """筛选指定月份的信号，每标的取最新一条，按 alpha_score 降序取前 top_n。

    Returns:
        (ranked_symbols, reason_map) — reason_map 为 {symbol: reason_text}
    """
    month_sigs = [s for s in signals if s.get("timestamp", "").startswith(target_month)]
    if not month_sigs:
        logger.error("月份 %s 无信号数据", target_month)
        sys.exit(1)

    # 每标的取最新一条
    best: dict[str, dict] = {}
    for s in month_sigs:
        sym = s["symbol"]
        if sym not in best or s["timestamp"] > best[sym]["timestamp"]:
            best[sym] = s

    ranked = sorted(
        best.values(),
        key=lambda x: x.get("alpha_score", 0),
        reverse=True,
    )

    top = ranked[:min(top_n, len(ranked))]
    reason_map = {s["symbol"]: s.get("reason", "") for s in top}
    syms = [s["symbol"] for s in top]

    logger.info(
        "月份 %s: %d 标的 → 取前 %d: %s",
        target_month, len(best), len(top),
        ", ".join(f"{s}({s['alpha_score']:.3f})" for s in top),
    )
    return syms, reason_map


# ---------------------------------------------------------------------------
# Capital / Weight calculation
# ---------------------------------------------------------------------------

def compute_capital(
    current: dict[str, dict[str, float]],
    prices: dict[str, float],
    specified: float | None,
) -> float:
    """计算组合总资产：用户指定 > 持仓市值 > 默认值。"""
    if specified is not None:
        return specified
    if current:
        total = sum(
            pos["shares"] * prices.get(sym, pos.get("avg_cost", 0))
            for sym, pos in current.items()
        )
        if total > 0:
            logger.info("根据持仓计算总资产: %.0f", total)
            return total
    logger.info("使用默认总资产: %.0f", DEFAULT_CAPITAL)
    return DEFAULT_CAPITAL


# ---------------------------------------------------------------------------
# Trade generation
# ---------------------------------------------------------------------------

def generate_trades(
    target_symbols: list[str],
    target_weight: float,
    current: dict[str, dict[str, float]],
    prices: dict[str, float],
    capital: float,
    reason_map: dict[str, str],
) -> list[dict[str, Any]]:
    """对比目标组合与当前持仓，生成调仓指令。

    Returns:
        list of {symbol, action, target_weight, current_weight, shares, reason, price}
    """
    all_syms = sorted(set(target_symbols) | set(current.keys()))
    trades: list[dict[str, Any]] = []

    for sym in all_syms:
        in_target = sym in target_symbols
        tw = target_weight if in_target else 0.0

        pos = current.get(sym, {})
        shares_held = pos.get("shares", 0.0)
        price = prices.get(sym, 0.0)

        if price <= 0:
            logger.warning("%s 无有效价格，跳过", sym)
            continue

        current_value = shares_held * price
        cw = current_value / capital if capital > 0 else 0.0

        # 确定操作
        if tw == 0.0 and cw > 0.0:
            action = "卖出"
            target_shares = 0
        elif tw > 0.0 and cw == 0.0:
            action = "买入"
            target_shares = int(tw * capital / price)
        elif tw > 0 and cw > 0:
            if abs(tw - cw) < WEIGHT_TOLERANCE:
                action = "持有"
                target_shares = int(shares_held)
            else:
                action = "调整"
                target_shares = int(tw * capital / price)
        else:
            continue  # 既不在目标也不在持仓

        share_diff = target_shares - int(shares_held)

        trades.append({
            "symbol": sym,
            "action": action,
            "target_weight": tw,
            "current_weight": cw,
            "shares": share_diff,
            "reason": reason_map.get(sym, ""),
            "price": price,
        })

    return trades


# ---------------------------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------------------------

def format_checklist(
    trades: list[dict[str, Any]],
    month: str,
    capital: float,
    top_n: int,
) -> str:
    """将调仓指令格式化为 Markdown 清单。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# 月度交易清单 — {month}",
        "",
        f"- **生成时间**: {now}",
        f"- **目标持仓数**: {top_n}",
        f"- **总资产**: {capital:,.0f} CNY",
        f"- **策略**: 等权配置，按 alpha_score 排名取前 {top_n} 名",
        "",
        "## 调仓指令",
        "",
        "| 代码 | 操作 | 目标权重 | 当前权重 | 交易股数 | 原因 |",
        "|------|------|----------|----------|----------|------|",
    ]

    for t in trades:
        tw_s = f"{t['target_weight']:.1%}" if t["target_weight"] > 0 else "-"
        cw_s = f"{t['current_weight']:.1%}" if t["current_weight"] > 0 else "-"
        sh_s = f"{t['shares']:+,d}" if t["shares"] != 0 else "0"
        reason = t["reason"][:50] if t["reason"] else "-"
        lines.append(
            f"| {t['symbol']} | {t['action']} | {tw_s} | {cw_s} | {sh_s} | {reason} |"
        )

    # 汇总
    counts: dict[str, int] = defaultdict(int)
    for t in trades:
        counts[t["action"]] += 1

    lines.extend(["", "## 汇总", "", "| 操作 | 数量 |", "|------|------|"])
    for action in ["买入", "卖出", "调整", "持有"]:
        if counts.get(action, 0) > 0:
            lines.append(f"| {action} | {counts[action]} |")

    # 换手率估算
    turnover = sum(
        abs(t["target_weight"] - t["current_weight"]) for t in trades
    ) / 2
    lines.extend(["", f"**预估换手率**: {turnover:.1%}", ""])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    factor_dir = data_dir / "factors"
    signal_path = (
        Path(args.signal_path) if args.signal_path
        else data_dir / "signals" / "all.jsonl"
    )

    # 1. 加载信号
    signals = load_signals(signal_path)
    if not signals:
        logger.error("无信号数据")
        sys.exit(1)

    # 2. 确定目标月份
    target_month = args.month or detect_month(signals)

    # 3. 按 alpha_score 排名，取前 N 标的
    top_symbols, reason_map = rank_symbols(signals, target_month, args.top_n)

    # 4. 获取最新价格（扫描因子目录下所有标的）
    factor_symbols = sorted(
        f.stem for f in factor_dir.glob("*.jsonl")
    )
    # 还原为 symbol 格式: "sh_600000" → "sh.600000", "AAPL" 保持 "AAPL"
    def _stem_to_symbol(stem: str) -> str:
        if "_" in stem:
            return stem.replace("_", ".", 1)
        return stem

    all_factor_syms = [_stem_to_symbol(s) for s in factor_symbols]
    prices = load_prices(all_factor_syms, factor_dir)
    if not prices:
        logger.error("无法获取任何价格数据")
        sys.exit(1)

    # 5. 当前持仓
    current = load_current_portfolio(args.current)

    # 6. 总资产
    capital = compute_capital(current, prices, args.capital)

    # 7. 等权目标权重
    weight = 1.0 / len(top_symbols) if top_symbols else 0.0

    # 8. 生成调仓指令
    trades = generate_trades(top_symbols, weight, current, prices, capital, reason_map)

    # 9. 格式化
    checklist = format_checklist(trades, target_month, capital, len(top_symbols))

    # 10. 输出
    default_out = (
        ROOT / "outputs" / "signals" / f"{target_month}_trade_checklist.md"
    )
    out = Path(args.output) if args.output else default_out

    if args.dry_run:
        print("=" * 60)
        print("  DRY RUN — 预览模式（未写入文件）")
        print("=" * 60)
        print()
        print(checklist)
        print(f"[generate_signals] 共 {len(trades)} 条调仓指令（预览）")
        print(f"[generate_signals] 添加 --execute 将写入: {out}")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(checklist)
        logger.info("已写入: %s", out)
        print(f"[generate_signals] 已写入: {out}")
        print(f"[generate_signals] 共 {len(trades)} 条调仓指令")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s | %(message)s"
    )
    main()
