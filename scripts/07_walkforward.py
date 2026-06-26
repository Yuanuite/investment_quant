"""Step 7: Walk-Forward 滚动窗口验证。训练→测试→滚动，防止过拟合。

Modes:
  python 07_walkforward.py                  # 默认 train/test split（保持向后兼容）
  python 07_walkforward.py --rolling         # 滚动 OOS 窗口 + IC Decay 追踪
  python 07_walkforward.py --rolling --window-months 24 --step-months 3
"""
import sys, math, argparse, json
from pathlib import Path
from itertools import accumulate
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import FactorRow, write_parquet, read_data, discover_symbols
from alphas.momentum import MomentumAlpha
from alphas.mean_reversion import MeanReversionAlpha
from alphas.aggregator import AlphaAggregator
from risk import PositionSizer, MaxPositionsGuard, MaxDrawdownGuard, apply_risk_chain
from sop.schemas import AlphaSignal, PortfolioState, Fill


ALPHAS = [MomentumAlpha(), MeanReversionAlpha()]
GUARDS = [
    PositionSizer(cfg.max_position_pct),
    MaxPositionsGuard(cfg.max_positions),
    MaxDrawdownGuard(cfg.max_drawdown_pct, cfg.initial_cash),
]
HORIZONS = (1, 5, 10, 21)
TRADING_DAYS_PER_MONTH = 21
WARMUP = cfg.sma_periods[1] + 10  # 70 bars


# ---------------------------------------------------------------------------
# 基准数据加载
# ---------------------------------------------------------------------------

def _load_benchmark_rows(factor_dir: Path) -> list[FactorRow]:
    """从 data/factors/ 加载基准 FactorRow 数据，不可用时返回空列表。"""
    from sop.config import cfg
    bm_sym = cfg.benchmark_symbol.replace(".", "_")
    for ext in (".parquet", ".jsonl"):
        bench_path = factor_dir / f"{bm_sym}{ext}"
        if bench_path.exists():
            return read_data(str(bench_path), FactorRow)
    return []


def _benchmark_return_for_window(
    bench_rows: list[FactorRow], start_ts: str, end_ts: str,
) -> float:
    """计算基准在时间窗口内的累计收益。"""
    if not bench_rows:
        return 0.0
    window = sorted(
        [r for r in bench_rows if start_ts <= r.timestamp[:10] <= end_ts],
        key=lambda r: r.timestamp,
    )
    if len(window) < 2 or window[0].close <= 0:
        return 0.0
    return (window[-1].close - window[0].close) / window[0].close


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation. Returns 0 on insufficient data."""
    n = len(x)
    if n < 3:
        return 0.0
    def _rank(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        j = 0
        while j < n:
            k = j
            while k < n and vals[order[k]] == vals[order[j]]:
                k += 1
            avg = (j + k + 1) / 2.0  # 1-based average rank
            for idx in range(j, k):
                ranks[order[idx]] = avg
            j = k
        return ranks
    rx, ry = _rank(x), _rank(y)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    den = (sum((r - mean_rx) ** 2 for r in rx) * sum((r - mean_ry) ** 2 for r in ry)) ** 0.5
    return num / den if den > 1e-12 else 0.0


def _metrics_from_equity(equity: list[float]) -> dict:
    """Derive return / sharpe / max_dd from equity curve."""
    if len(equity) < 2:
        return {"return": 0.0, "sharpe": 0.0, "max_dd": 0.0}
    initial = equity[0]
    final = equity[-1]
    ret = (final - initial) / initial if initial > 0 else 0.0
    daily = [(equity[i] - equity[i - 1]) / equity[i - 1] for i in range(1, len(equity)) if equity[i - 1] > 0]
    if not daily:
        return {"return": ret, "sharpe": 0.0, "max_dd": 0.0}
    avg = sum(daily) / len(daily)
    var = sum((r - avg) ** 2 for r in daily) / len(daily)
    std = var ** 0.5
    sharpe = (avg / std) * math.sqrt(252) if std > 1e-12 else 0.0
    peak = initial
    max_dd = 0.0
    for eq in equity:
        peak = max(peak, eq)
        dd = (peak - eq) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
    return {"return": ret, "sharpe": sharpe, "max_dd": max_dd}


# ---------------------------------------------------------------------------
# 核心回测（保持原有逻辑不变）
# ---------------------------------------------------------------------------

def _backtest_window(
    factor_rows: list[FactorRow],
    aggregator: AlphaAggregator,
    initial_cash: float,
) -> dict:
    """在单窗口内运行信号生成 + 风控 + 撮合，返回该窗口指标。"""
    ws = WARMUP
    portfolio = PortfolioState(cash=initial_cash, positions={}, equity=initial_cash)
    fills = []
    equity = [initial_cash]
    prices = {}

    for i in range(ws, len(factor_rows)):
        row = factor_rows[i]
        history = factor_rows[max(0, i - ws): i + 1]
        prices[row.symbol] = row.close

        opp = aggregator.evaluate(row, history)
        if opp is None:
            equity.append(portfolio.cash + sum(
                qty * prices.get(s, row.close) for s, qty in portfolio.positions.items()
            ))
            continue

        sig = AlphaSignal(opp.symbol, opp.timestamp, opp.side, opp.expected_return, opp.confidence, "agg", opp.reason)
        decision = apply_risk_chain(sig, portfolio, prices, GUARDS)
        if not decision.approved or decision.size <= 0:
            equity.append(portfolio.cash + sum(
                qty * prices.get(s, row.close) for s, qty in portfolio.positions.items()
            ))
            continue

        size = decision.size
        price = row.close
        if sig.side == "buy" and size * price <= portfolio.cash:
            portfolio.cash -= size * price
            portfolio.positions[row.symbol] = portfolio.positions.get(row.symbol, 0) + size
            fills.append(Fill(row.symbol, row.timestamp, "buy", size, price, "agg"))
        elif sig.side == "sell":
            qty = min(size, portfolio.positions.get(row.symbol, 0))
            if qty > 0:
                portfolio.cash += qty * price
                portfolio.positions[row.symbol] -= qty
                fills.append(Fill(row.symbol, row.timestamp, "sell", qty, price, "agg"))

        equity.append(portfolio.cash + sum(
            qty * prices.get(s, price) for s, qty in portfolio.positions.items()
        ))

    final_eq = equity[-1] if equity else initial_cash
    ret = (final_eq - initial_cash) / initial_cash
    daily = [(equity[i] - equity[i - 1]) / equity[i - 1] for i in range(1, len(equity)) if equity[i - 1] > 0]
    avg = sum(daily) / len(daily) if daily else 0
    std = (sum((r - avg) ** 2 for r in daily) / len(daily)) ** 0.5 if daily else 1e-9
    sharpe = (avg / std) * math.sqrt(252) if std > 0 else 0
    peak = initial_cash
    max_dd = 0.0
    for eq in equity:
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak if peak > 0 else 0)

    return {"return": ret, "sharpe": sharpe, "max_dd": max_dd, "trades": len(fills), "equity": equity,
            "benchmark_return": 0.0, "excess_return": 0.0}


# ---------------------------------------------------------------------------
# IC Decay 计算（新增）
# ---------------------------------------------------------------------------

def _compute_ic_decay(
    rows: list[FactorRow],
    aggregator: AlphaAggregator,
    warmup: int = WARMUP,
) -> dict:
    """对一段数据生成信号，计算各预测期的 forward return 及 IC。

    返回:
      {"ic_1d": ..., "ic_5d": ..., "ic_10d": ..., "ic_21d": ...,
       "n_signals": int, "records": [{timestamp, symbol, expected_return, fw_1d, ...}]}
    """
    records = []
    for i in range(warmup, len(rows)):
        row = rows[i]
        history = rows[max(0, i - warmup): i + 1]
        opp = aggregator.evaluate(row, history)
        if opp is None:
            continue
        rec = {
            "timestamp": row.timestamp,
            "symbol": row.symbol,
            "expected_return": opp.expected_return,
            "confidence": opp.confidence,
            "side": opp.side,
        }
        for h in HORIZONS:
            if i + h < len(rows) and rows[i].close > 0:
                rec[f"fw_{h}d"] = (rows[i + h].close - rows[i].close) / rows[i].close
        records.append(rec)

    result = {"n_signals": len(records), "records": records}
    for h in HORIZONS:
        fw_key = f"fw_{h}d"
        pairs = [(r["expected_return"], r[fw_key]) for r in records if fw_key in r]
        ic = _spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 5 else None
        result[f"ic_{h}d"] = ic
    return result


# ---------------------------------------------------------------------------
# 滚动 OOS 窗口生成
# ---------------------------------------------------------------------------

def _rolling_windows(
    rows: list[FactorRow],
    window_months: int,
    step_months: int,
) -> list[dict]:
    """将时序数据切分为滚动窗口，每个窗口包含 train 段和 OOS 段。

    返回 [{"train": rows, "oos": rows, "train_start": str, "train_end": str,
            "oos_start": str, "oos_end": str}, ...]
    """
    window_bars = window_months * TRADING_DAYS_PER_MONTH
    step_bars = step_months * TRADING_DAYS_PER_MONTH
    oos_bars = step_bars
    min_required = WARMUP + window_bars + oos_bars

    if len(rows) < min_required:
        return []

    windows = []
    start = 0
    while start + window_bars + oos_bars <= len(rows):
        train_end = start + window_bars
        oos_end = train_end + oos_bars
        windows.append({
            "train": rows[start:train_end],
            "oos": rows[train_end:oos_end],
            "train_start": rows[start].timestamp,
            "train_end": rows[train_end - 1].timestamp,
            "oos_start": rows[train_end].timestamp,
            "oos_end": rows[oos_end - 1].timestamp,
        })
        start += step_bars
    return windows


# ---------------------------------------------------------------------------
# 滚动 OOS 主流程（新增 opt-in）
# ---------------------------------------------------------------------------

def run_rolling_oos(
    symbols: list[str],
    factor_dir: Path,
    out_dir: Path,
    window_months: int = 12,
    step_months: int = 1,
) -> list[dict]:
    """对每个标的运行滚动 OOS 窗口验证，生成 IC decay 时序。

    每窗口先做回测，再做 IC decay 分析，结果写入 oos_decay.parquet。
    """
    all_decay = []
    first_ts = last_ts = ""
    bench_rows = _load_benchmark_rows(factor_dir)

    for sym in symbols:
        rows = read_data(str(factor_dir / f"{sym.replace('.', '_')}.parquet"), FactorRow)
        if len(rows) < WARMUP + window_months * TRADING_DAYS_PER_MONTH + step_months * TRADING_DAYS_PER_MONTH:
            print(f"[07_wf] 跳过 {sym}: 数据不足 (n={len(rows)})")
            continue

        windows = _rolling_windows(rows, window_months, step_months)
        if not windows:
            print(f"[07_wf] 跳过 {sym}: 无可用滚动窗口")
            continue

        if not first_ts:
            first_ts = windows[0]["oos_start"]
        last_ts = windows[-1]["oos_end"]

        for wi, w in enumerate(windows):
            aggregator = AlphaAggregator(ALPHAS, weights=cfg.alpha_weights)

            # --- 回测: 用 train 尾部做 warmup + oos 做实盘 ---
            backtest_input = w["train"][-WARMUP:] + w["oos"]
            bt = _backtest_window(backtest_input, aggregator, cfg.initial_cash)
            metrics = _metrics_from_equity(bt["equity"])

            # --- 基准对比 ---
            bm_ret = _benchmark_return_for_window(bench_rows, w["oos_start"], w["oos_end"])

            # --- IC Decay: 对整个 OOS 段计算 ---
            ic_decay = _compute_ic_decay(backtest_input, aggregator)
            # 切出 OOS 段的 signal records
            oos_start_idx = len(w["train"][-WARMUP:])
            oos_signal_count = sum(
                1 for r in ic_decay.get("records", [])
                if r["timestamp"] >= w["oos_start"]
            )

            entry = {
                "window": wi,
                "symbol": sym,
                "train_start": w["train_start"],
                "train_end": w["train_end"],
                "oos_start": w["oos_start"],
                "oos_end": w["oos_end"],
                "return": round(metrics["return"], 6),
                "sharpe": round(metrics["sharpe"], 4),
                "max_dd": round(metrics["max_dd"], 4),
                "trades": bt["trades"],
                "n_signals": ic_decay["n_signals"],
                "benchmark_return": round(bm_ret, 6),
                "excess_return": round(metrics["return"] - bm_ret, 6),
            }
            for h in HORIZONS:
                entry[f"ic_{h}d"] = round(ic_decay.get(f"ic_{h}d", 0) or 0, 6)
            all_decay.append(entry)

            print(f"[07_wf] {sym} w{wi:02d} [{w['oos_start'][:10]}..{w['oos_end'][:10]}]  "
                  f"ret={metrics['return']:.2%} bm={bm_ret:.2%} xs={metrics['return']-bm_ret:.2%}  "
                  f"IC 1d/5d/10d/21d: "
                  f"{ic_decay.get('ic_1d','NA') or 0:.3f}/"
                  f"{ic_decay.get('ic_5d','NA') or 0:.3f}/"
                  f"{ic_decay.get('ic_10d','NA') or 0:.3f}/"
                  f"{ic_decay.get('ic_21d','NA') or 0:.3f}")

    # 写入 Parquet
    decay_path = out_dir / "oos_decay.parquet"
    write_parquet(str(decay_path), all_decay)
    print(f"\n[07_wf] IC decay 时序已写入 {decay_path}  ({len(all_decay)} 行)")

    if first_ts:
        print(f"[07_wf] 覆盖区间: {first_ts[:10]} → {last_ts[:10]}")
    return all_decay


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Walk-Forward 验证")
    ap.add_argument("--rolling", action="store_true",
                    help="启用滚动 OOS 窗口验证 + IC Decay 追踪（默认使用 train/test split）")
    ap.add_argument("--window-months", type=int, default=12,
                    help="滚动窗口训练期长度（月），默认 12")
    ap.add_argument("--step-months", type=int, default=1,
                    help="滚动步长（月），同时也是 OOS 测试期长度，默认 1")
    args = ap.parse_args()

    factor_dir = Path(cfg.data_dir) / "factors"
    symbols = discover_symbols(str(factor_dir)) or cfg.symbols
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 滚动 OOS 模式（opt-in）----
    if args.rolling:
        print(f"[07_wf] 滚动 OOS 模式: window={args.window_months}m  step={args.step_months}m")
        run_rolling_oos(symbols, factor_dir, out_dir,
                        window_months=args.window_months,
                        step_months=args.step_months)
        return

    # ---- 经典 train/test split 模式（默认，保持不变）----
    train_ratio = 0.6
    windows = []
    bench_rows = _load_benchmark_rows(factor_dir)

    for sym in symbols:
        rows = read_data(str(factor_dir / f"{sym.replace('.', '_')}.parquet"), FactorRow)
        if len(rows) < 100:
            continue
        split = int(len(rows) * train_ratio)

        # 训练窗口：用来"学"参数（这里简化为跑一遍获取baseline）
        train_rows = rows[:split]
        aggregator_train = AlphaAggregator(ALPHAS, weights=cfg.alpha_weights)
        train_result = _backtest_window(train_rows, aggregator_train, cfg.initial_cash)
        train_result["window"] = "train"
        train_result["symbol"] = sym
        train_result["start"] = train_rows[0].timestamp
        train_result["end"] = train_rows[-1].timestamp
        bm_train = _benchmark_return_for_window(
            bench_rows, train_rows[0].timestamp, train_rows[-1].timestamp)
        train_result["benchmark_return"] = bm_train
        train_result["excess_return"] = train_result["return"] - bm_train

        # 测试窗口：真正的"未来数据"验证
        test_rows = rows[split:]
        aggregator_test = AlphaAggregator(ALPHAS, weights=cfg.alpha_weights)
        test_result = _backtest_window(test_rows, aggregator_test, cfg.initial_cash)
        test_result["window"] = "test"
        test_result["symbol"] = sym
        test_result["start"] = test_rows[0].timestamp
        test_result["end"] = test_rows[-1].timestamp
        bm_test = _benchmark_return_for_window(
            bench_rows, test_rows[0].timestamp, test_rows[-1].timestamp)
        test_result["benchmark_return"] = bm_test
        test_result["excess_return"] = test_result["return"] - bm_test

        windows.extend([train_result, test_result])
        train_result.pop("equity", None)
        test_result.pop("equity", None)

        print(f"[07_wf] {sym}: train ret={train_result['return']:.2%} (bm={bm_train:.2%})  |  "
              f"test ret={test_result['return']:.2%} (bm={bm_test:.2%})")

    write_parquet(str(out_dir / "walkforward.parquet"), windows)
    total_ret = sum(w["return"] for w in windows if w["window"] == "test")
    print(f"\n[07_wf] combined test return: {total_ret:.2%}")


if __name__ == "__main__":
    main()
