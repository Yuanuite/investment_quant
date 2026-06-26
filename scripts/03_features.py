"""Step 3: 因子计算。从 clean bar 生成 FactorRow，合并基本面因子，横截面处理。"""
from __future__ import annotations
import sys
from pathlib import Path
from collections import deque, defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import Bar, FactorRow, FundamentalRow, read_data, write_jsonl, discover_symbols
from sop.industry import SectorUniverse
from sop.factor_processing import winsorize, standardize


def compute_factors(bars: list[Bar]) -> list[FactorRow]:
    """滚动计算 SMA、波动率、RSI、布林带。用 deque 做滚动窗口，纯标准库。"""
    closes: deque[float] = deque(maxlen=cfg.sma_periods[1])
    rows = []
    gains = deque(maxlen=cfg.rsi_period)
    losses = deque(maxlen=cfg.rsi_period)

    for i, b in enumerate(bars):
        closes.append(b.close)
        row = FactorRow(symbol=b.symbol, timestamp=b.timestamp, close=b.close, volume=b.volume)
        row.up_limit = b.up_limit
        row.down_limit = b.down_limit
        row.is_suspended = b.is_suspended

        n = len(closes)
        if n >= cfg.sma_periods[0]:
            row.sma_20 = sum(list(closes)[-cfg.sma_periods[0]:]) / cfg.sma_periods[0]
        if n >= cfg.sma_periods[1]:
            row.sma_60 = sum(list(closes)[-cfg.sma_periods[1]:]) / cfg.sma_periods[1]
        if n >= cfg.volatility_period:
            window = list(closes)[-cfg.volatility_period:]
            mean = sum(window) / len(window)
            row.volatility_20 = (sum((x - mean) ** 2 for x in window) / len(window)) ** 0.5 / mean

        # RSI
        if i > 0:
            delta = b.close - bars[i - 1].close
            gains.append(max(delta, 0))
            losses.append(max(-delta, 0))
        if len(gains) == cfg.rsi_period and len(losses) == cfg.rsi_period:
            avg_gain = sum(gains) / cfg.rsi_period
            avg_loss = sum(losses) / cfg.rsi_period
            row.rsi_14 = 100.0 - 100.0 / (1 + avg_gain / avg_loss) if avg_loss > 0 else 100.0

        # Bollinger Bands
        if n >= cfg.bb_period:
            window = list(closes)[-cfg.bb_period:]
            mean = sum(window) / len(window)
            std = (sum((x - mean) ** 2 for x in window) / len(window)) ** 0.5
            row.bb_upper = mean + 2 * std
            row.bb_lower = mean - 2 * std

        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 基本面因子
# ---------------------------------------------------------------------------

_FUND_FIELDS = [
    "roe", "roa", "pe_ttm", "pb", "debt_to_assets",
    "gross_margin", "net_margin", "revenue_yoy", "profit_yoy", "total_mv",
]


def _report_period_to_float(rp: str) -> float:
    """'2024-03-31' → 20240331.0"""
    return float(rp.replace("-", ""))


def load_fundamental_data(fund_dir: Path) -> dict[str, list[FundamentalRow]]:
    """加载基本面数据，按 symbol 分组并按公告日期升序排列（用于 point-in-time 查询）。"""
    if not fund_dir.exists():
        return {}
    data: dict[str, list[FundamentalRow]] = {}
    for fpath in fund_dir.glob("*.jsonl"):
        sym = fpath.stem.replace("_", ".", 1)
        rows = read_data(str(fpath), FundamentalRow)
        data[sym] = sorted(rows, key=lambda r: r.timestamp)
    return data


def merge_fundamental(rows: list[FactorRow],
                      fund_data: dict[str, list[FundamentalRow]]) -> None:
    """Point-in-time 合并：取公告日在因子时间当日或之前的最新一期财报，写入 extra。"""
    if not fund_data:
        return
    for row in rows:
        fund_rows = fund_data.get(row.symbol, [])
        if not fund_rows:
            continue
        best = None
        for fr in fund_rows:
            if fr.timestamp <= row.timestamp:
                best = fr
            else:
                break
        if best is None:
            continue
        for field in _FUND_FIELDS:
            val = getattr(best, field, 0.0)
            if val != 0.0:
                row.extra[field] = val
        # 供 fundamental alphas 做 QoQ/YoY 比较
        if best.report_period:
            row.extra["report_period"] = _report_period_to_float(best.report_period)


# ---------------------------------------------------------------------------
# 因子处理管线
# ---------------------------------------------------------------------------

def _collect_factor_values(rows: list[FactorRow]) -> list[str]:
    """收集所有待处理的因子字段名（技术因子 + extra 中的基本面因子）。"""
    tech_fields = ["sma_20", "sma_60", "volatility_20", "rsi_14", "bb_upper", "bb_lower"]
    extra_keys: set[str] = set()
    for r in rows:
        extra_keys.update(r.extra.keys())
    return tech_fields + sorted(extra_keys)


def apply_factor_pipeline(rows: list[FactorRow]) -> None:
    """横截面 winsorize → standardize，按时间戳分组逐字段处理。"""
    if len(rows) < 5:
        return

    fields = _collect_factor_values(rows)
    tech_fields = {"sma_20", "sma_60", "volatility_20", "rsi_14", "bb_upper", "bb_lower"}

    # 按时间戳分组
    by_ts: dict[str, list[FactorRow]] = defaultdict(list)
    for r in rows:
        by_ts[r.timestamp].append(r)

    for group in by_ts.values():
        if len(group) < 5:  # 截面太小，不处理
            continue
        for field in fields:
            is_tech = field in tech_fields
            values = [getattr(r, field) if is_tech else r.extra.get(field, 0.0) for r in group]
            # 全零 / 全常量跳过
            if all(v == values[0] for v in values):
                continue
            wv = winsorize(values)
            zv = standardize(wv)
            for r, z in zip(group, zv):
                if is_tech:
                    setattr(r, field, z)
                else:
                    r.extra[field] = z


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    clean_dir = Path(cfg.data_dir) / "clean"
    symbols = discover_symbols(str(clean_dir)) or cfg.symbols
    symbols = SectorUniverse.from_config(cfg).apply(symbols)
    out_dir = Path(cfg.data_dir) / "factors"
    out_dir.mkdir(parents=True, exist_ok=True)

    fund_dir = Path(cfg.data_dir) / "raw" / "fundamental"
    fund_data = load_fundamental_data(fund_dir)
    if fund_data:
        print(f"[03_features] Loaded fundamental data for {len(fund_data)} symbols")
    else:
        print("[03_features] No fundamental data found, using technical factors only")

    all_rows: list[FactorRow] = []
    for sym in symbols:
        bars = read_data(str(clean_dir / f"{sym.replace('.', '_')}.jsonl"), Bar)
        rows = compute_factors(bars)
        merge_fundamental(rows, fund_data)
        all_rows.extend(rows)
        print(f"[03_features] {sym}: {len(rows)} rows")

    # 全量横截面因子处理管线
    apply_factor_pipeline(all_rows)

    # 写回按 symbol 拆分的输出文件
    by_sym: dict[str, list[FactorRow]] = defaultdict(list)
    for r in all_rows:
        by_sym[r.symbol].append(r)
    for sym, rows in by_sym.items():
        write_jsonl(str(out_dir / f"{sym.replace('.', '_')}.jsonl"), rows)

    print(f"[03_features] Done: {len(all_rows)} total rows, {len(by_sym)} symbols")


if __name__ == "__main__":
    main()
