"""Step 6: 事件驱动回测。日度/月度/季度调仓，Core-Satellite 模式，高级指标。

所有新功能通过 cfg 控制，默认行为（日度 + 单组合）保持不变。
"""
from __future__ import annotations
import sys, math, logging, bisect
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import (
    AlphaSignal, FactorRow, Bar, Fill, PortfolioState, BacktestResult, TurnoverRecord,
    read_data, write_jsonl, discover_symbols,
)
from sop.industry import SectorUniverse
from risk import (
    PositionSizer, MaxPositionsGuard, MaxDrawdownGuard,
    TurnoverGuard, SinglePositionGuard, apply_risk_chain,
)

# --- New modules with graceful degradation ---
try:
    from sop.commission import OrderCost, PriceRelatedSlippage, apply_cost
    _HAS_COMMISSION = True
except ImportError:
    _HAS_COMMISSION = False

try:
    from sop.dividend import DividendProcessor, load_dividends
    _HAS_DIVIDEND = True
except ImportError:
    _HAS_DIVIDEND = False

try:
    from sop.data_cache import DataCache
    _HAS_DATA_CACHE = True
except ImportError:
    _HAS_DATA_CACHE = False

logger = logging.getLogger("06_backtest")


# ---------------------------------------------------------------------------
# Rebalance date helpers (sop/calendar.py)
# ---------------------------------------------------------------------------

def _get_rebalance_dates(start: str, end: str, freq: str) -> set[str] | None:
    """Build set of rebalance dates (YYYY-MM-DD), or None for daily mode."""
    if freq == "daily":
        return None
    from sop.calendar import next_rebalance_date
    dates, d = set(), start
    while True:
        d = next_rebalance_date(d, freq)
        if d > end:
            break
        dates.add(d)
    return dates


def _filter_rebalance_dates(
    opportunities: list[dict], rebalance_dates: set[str] | None,
) -> list[dict]:
    """Drop signals whose date is not a rebalance date."""
    if rebalance_dates is None:
        return opportunities
    filtered = [opp for opp in opportunities
                if opp["timestamp"][:10] in rebalance_dates]
    logger.info("Rebalance=%s: %d -> %d signals",
                cfg.rebalance_frequency, len(opportunities), len(filtered))
    return filtered


# ---------------------------------------------------------------------------
# Bias detection (runs once at start, per sop/bias_detection.py)
# ---------------------------------------------------------------------------

def _run_bias_checks(factor_data: dict[str, list[FactorRow]]) -> None:
    """Run lookahead and survivorship bias detection using sop module."""
    try:
        import pandas as pd
        from sop.bias_detection import detect_lookahead, detect_survivorship
    except ImportError:
        logger.info("Bias checks skipped: pandas not available")
        return

    syms = list(factor_data.keys())
    if len(syms) < 2:
        return

    all_ts = sorted({r.timestamp for rows in factor_data.values() for r in rows})
    if len(all_ts) < 10:
        logger.info("Bias checks skipped: insufficient periods (%d)", len(all_ts))
        return

    # Build T x N DataFrames: close prices -> returns, RSI as factor proxy
    close_rows, rsi_rows = [], []
    for ts in all_ts:
        c_row = {"timestamp": ts}
        r_row = {"timestamp": ts}
        for sym in syms:
            rows = factor_data.get(sym, [])
            m = next((r for r in rows if r.timestamp == ts), None)
            c_row[sym] = m.close if m and m.close > 0 else None
            r_row[sym] = m.rsi_14 if m else None
        close_rows.append(c_row)
        rsi_rows.append(r_row)

    close_df = pd.DataFrame(close_rows).set_index("timestamp")
    returns_df = close_df.pct_change().dropna(how="all")
    factor_df = pd.DataFrame(rsi_rows).set_index("timestamp")

    la = detect_lookahead(factor_df, returns_df)
    logger.info("Bias[lookahead] clean=%s severity=%s mean_corr=%.4f",
                la["is_clean"], la["severity"],
                la["details"].get("mean_correlation", 0))

    universe_start = {s for s in syms
                      if any(r.timestamp == all_ts[0] and r.close > 0
                             for r in factor_data.get(s, []))}
    universe_end = {s for s in syms
                    if any(r.timestamp == all_ts[-1] and r.close > 0
                           for r in factor_data.get(s, []))}
    sv = detect_survivorship(universe_start, universe_end)
    logger.info("Bias[survivorship] clean=%s severity=%s survival_rate=%.2f",
                sv["is_clean"], sv["severity"],
                sv["details"].get("survival_rate", 1))

    if not la["is_clean"] or not sv["is_clean"]:
        logger.warning("Bias checks flagged — review results before trusting backtest")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _build_guards() -> list:
    """Build risk-guard chain from config."""
    guards = [
        PositionSizer(cfg.max_position_pct),
        MaxPositionsGuard(cfg.max_positions),
        MaxDrawdownGuard(cfg.max_drawdown_pct, cfg.initial_cash),
    ]
    if cfg.max_monthly_turnover < 1.0:
        guards.append(TurnoverGuard(cfg.max_monthly_turnover))
    if cfg.max_position_pct <= 0.15:
        guards.append(SinglePositionGuard(cfg.max_position_pct))
    return guards


def _build_price_cache(data: dict[str, list[FactorRow]]) -> dict[str, tuple[list[str], list[float]]]:
    """Pre-build (timestamps, prices) per symbol for O(log n) price lookup."""
    cache = {}
    for sym, rows in data.items():
        sorted_rows = sorted(rows, key=lambda r: r.timestamp)
        cache[sym] = (
            [r.timestamp for r in sorted_rows],
            [r.close for r in sorted_rows],
        )
    return cache


_price_cache: dict[str, tuple[list[str], list[float]]] = {}
_data_cache: DataCache | None = None


def _build_data_cache(factor_data: dict[str, list[FactorRow]]) -> DataCache | None:
    """Build DataCache from factor_data for O(1) price lookups (graceful noop)."""
    if not _HAS_DATA_CACHE:
        return None
    bars_by_code: dict[str, list[Bar]] = {}
    for sym, rows in factor_data.items():
        bars_by_code[sym] = [
            Bar(symbol=sym, timestamp=r.timestamp,
                open=r.close, high=r.close, low=r.close, close=r.close,
                volume=r.volume)
            for r in rows
        ]
    dc = DataCache()
    dc.preload(bars_by_code)
    return dc


def _price_at(_data, symbol: str, ts: str) -> float:
    """O(log n) price lookup using pre-built cache (DataCache first when available)."""
    global _data_cache
    if _HAS_DATA_CACHE and _data_cache is not None:
        bar = _data_cache.get(symbol, ts[:10])
        if bar is not None:
            return bar.close
    entry = _price_cache.get(symbol)
    if not entry:
        return 0
    tss, prices = entry
    idx = bisect.bisect_right(tss, ts) - 1
    return prices[idx] if idx >= 0 else 0


def _current_weights(
    portfolio: PortfolioState,
    factor_data: dict[str, list[FactorRow]],
    ts: str,
) -> dict[str, float]:
    """Return {symbol: weight} from current portfolio state (legacy, uses _price_at)."""
    if portfolio.equity <= 0:
        return {s: 0.0 for s in portfolio.positions}
    return {s: (q * _price_at(factor_data, s, ts)) / portfolio.equity
            for s, q in portfolio.positions.items()}


def _current_weights_date(
    portfolio: PortfolioState,
    prices: dict[str, float],
) -> dict[str, float]:
    """Return {symbol: weight} from current portfolio using pre-built price dict."""
    eq = portfolio.cash + sum(
        qty * prices.get(s, 0.0) for s, qty in portfolio.positions.items()
    )
    if eq <= 0:
        return {s: 0.0 for s in portfolio.positions}
    return {s: (q * prices.get(s, 0.0)) / eq
            for s, q in portfolio.positions.items()}


def _update_equity(
    portfolio: PortfolioState,
    factor_data: dict[str, list[FactorRow]],
    ts: str,
) -> float:
    """Refresh portfolio.equity from current positions and return it."""
    positions_value = sum(
        qty * _price_at(factor_data, s, ts)
        for s, qty in portfolio.positions.items()
    )
    portfolio.equity = portfolio.cash + positions_value
    return portfolio.equity


def _record_turnover(
    before: dict[str, float], after: dict[str, float], date: str,
) -> list[TurnoverRecord]:
    """Produce TurnoverRecords for weight changes between two snapshots."""
    records = []
    for s in set(before) | set(after):
        old_w = before.get(s, 0.0)
        new_w = after.get(s, 0.0)
        if abs(old_w - new_w) > 1e-8:
            records.append(TurnoverRecord(
                timestamp=date, symbol=s,
                old_weight=old_w, new_weight=new_w,
                turnover_contribution=abs(old_w - new_w),
            ))
    return records


def _load_benchmark_from_disk(benchmark_symbol: str) -> list[FactorRow]:
    """尝试从 data/factors/ 目录加载基准数据。返回 FactorRow 列表或空列表。"""
    bench_path = Path(cfg.data_dir) / "factors" / f"{benchmark_symbol.replace('.', '_')}.jsonl"
    if bench_path.exists():
        try:
            return read_data(str(bench_path), FactorRow)
        except Exception:
            logger.debug("Failed to load benchmark from %s", bench_path)
    bench_path = bench_path.with_suffix(".jsonl")
    if bench_path.exists():
        try:
            return read_data(str(bench_path), FactorRow)
        except Exception:
            logger.debug("Failed to load benchmark from %s", bench_path)
    return []


def _benchmark_curve_for_dates(
    factor_data: dict[str, list[FactorRow]],
    benchmark_symbol: str,
    dates: list[str],
    initial_value: float,
) -> list[float]:
    """按策略交易日对齐基准净值曲线，归一化到 initial_value。

    先从 factor_data 查找基准数据，找不到则从磁盘回退加载。
    返回与 dates 长度一致的净值序列；若数据不可用返回空列表。
    """
    bench_rows = factor_data.get(benchmark_symbol, [])
    if len(bench_rows) < 2:
        bench_rows = _load_benchmark_from_disk(benchmark_symbol)
    if len(bench_rows) < 2:
        return []

    # 构建 date → close 映射
    bench_prices: dict[str, float] = {}
    for r in bench_rows:
        bench_prices[r.timestamp[:10]] = r.close

    # 按策略日期提取价格（forward-fill 处理缺失日期）
    prices: list[float] = []
    last_px = 0.0
    for d in dates:
        px = bench_prices.get(d, 0.0)
        if px <= 0 and last_px > 0:
            px = last_px
        if px > 0:
            prices.append(px)
            last_px = px

    if len(prices) < 2:
        return []

    # 归一化到策略初始资金
    norm_factor = initial_value / prices[0]
    return [p * norm_factor for p in prices]


def _dividend_positions_dict(portfolio: PortfolioState) -> dict[str, dict]:
    """Convert portfolio.positions {symbol: shares} to dividend format {code: {shares, cost_basis}}."""
    return {s: {"shares": q, "cost_basis": 0.0}
            for s, q in portfolio.positions.items() if q > 0}


def _sync_positions_from_dividend(portfolio: PortfolioState, pos_dict: dict[str, dict]) -> None:
    """Sync shares back from dividend position dict to portfolio.positions."""
    for s, p in pos_dict.items():
        portfolio.positions[s] = p["shares"]


def _apply_fill_commission(
    portfolio: PortfolioState, size: float, price: float, is_buy: bool,
    order_cost: OrderCost | None, slippage_param,
    total_commission: float, total_slippage: float,
) -> tuple[float, float]:
    """Deduct commission after a fill. Returns (new_total_commission, new_total_slippage)."""
    if not _HAS_COMMISSION or order_cost is None:
        return total_commission, total_slippage
    fill_value = size * price
    cost_result = apply_cost(fill_value, int(size), is_buy, order_cost, slippage_param)
    portfolio.cash -= cost_result["total_cost"]
    return total_commission + cost_result["commission"], total_slippage + cost_result["slippage"]


def _load_dividend_processor() -> DividendProcessor | None:
    """Load DividendProcessor from data/raw/dividend/dividends.jsonl if it exists."""
    if not _HAS_DIVIDEND:
        return None
    div_path = Path(cfg.data_dir) / "raw" / "dividend" / "dividends.jsonl"
    if not div_path.exists():
        return None
    try:
        div_data = load_dividends(str(div_path))
        if not div_data:
            return None
        return DividendProcessor(div_data)
    except Exception:
        logger.warning("Failed to load dividend data from %s", div_path)
        return None


# ---------------------------------------------------------------------------
# Metrics computation (shared by all modes)
# ---------------------------------------------------------------------------

def _compute_result(
    equity_curve: list[float],
    fills: list[Fill],
    turnover_records: list[TurnoverRecord],
    benchmark_curve: list[float],
    benchmark_symbol: str = "",
    trading_dates: list[str] | None = None,
    total_commission: float = 0.0,
    total_slippage: float = 0.0,
) -> BacktestResult:
    """Compute all metrics from backtest outputs, including benchmark-relative metrics."""
    if len(equity_curve) < 2:
        return BacktestResult(0, 0, 0, 0, 0)

    from sop.metrics import (
        information_ratio, sortino_ratio, calmar_ratio,
        max_drawdown_duration, alpha_beta_decomposition,
        tracking_error, excess_return, annual_win_rate_vs_benchmark,
    )

    initial = cfg.initial_cash
    total_return = (equity_curve[-1] - initial) / initial

    daily_rets = [
        (equity_curve[i] - equity_curve[i - 1]) / max(equity_curve[i - 1], 1)
        for i in range(1, len(equity_curve))
    ]

    # Sharpe ratio
    n = len(daily_rets)
    avg_ret = sum(daily_rets) / n if n else 0
    std_ret = (sum((r - avg_ret) ** 2 for r in daily_rets) / n) ** 0.5 if n else 1e-9
    sharpe = (avg_ret / std_ret) * math.sqrt(252) if std_ret > 0 else 0

    # Max drawdown
    peak = initial
    max_dd = 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak if peak > 0 else 0)

    # Win rate
    wins = sum(1 for f in fills if f.side == "sell")
    n_trades = len(fills)
    win_rate = wins / n_trades if n_trades else 0

    # --- 基准日收益（从净值曲线推导，保证长度对齐）---
    benchmark_rets: list[float] = []
    if len(benchmark_curve) == len(equity_curve) and len(benchmark_curve) > 1:
        benchmark_rets = [
            (benchmark_curve[i] - benchmark_curve[i - 1]) / max(benchmark_curve[i - 1], 1e-12)
            for i in range(1, len(benchmark_curve))
        ]

    # Advanced metrics from sop/metrics.py
    ir = information_ratio(daily_rets, benchmark_rets) if benchmark_rets else 0.0
    sr = sortino_ratio(daily_rets)
    cr = calmar_ratio(daily_rets, max_dd)
    dd_duration = max_drawdown_duration(equity_curve)
    ab = alpha_beta_decomposition(daily_rets, benchmark_rets) if benchmark_rets else {
        "alpha": 0.0, "beta": 0.0, "r_squared": 0.0,
    }

    # Average monthly one-sided turnover
    monthly_turnover = 0.0
    if turnover_records:
        total = sum(t.turnover_contribution for t in turnover_records)
        n_periods = len({t.timestamp[:7] for t in turnover_records})
        monthly_turnover = (total / n_periods) if n_periods else 0.0

    # --- 基准相对指标 ---
    bm_return = 0.0
    if len(benchmark_curve) >= 2 and benchmark_curve[0] > 0:
        bm_return = (benchmark_curve[-1] - benchmark_curve[0]) / benchmark_curve[0]

    excess = excess_return(daily_rets, benchmark_rets) if benchmark_rets else 0.0
    te = tracking_error(daily_rets, benchmark_rets) if benchmark_rets else 0.0
    bm_dd = 0.0
    if len(benchmark_curve) >= 2:
        peak_bm = benchmark_curve[0]
        for v in benchmark_curve:
            peak_bm = max(peak_bm, v)
            bm_dd = max(bm_dd, (peak_bm - v) / peak_bm if peak_bm > 0 else 0)

    win_rate_bm = 0.0
    if benchmark_rets and trading_dates and len(daily_rets) == len(trading_dates):
        win_rate_bm = annual_win_rate_vs_benchmark(daily_rets, benchmark_rets, trading_dates)

    return BacktestResult(
        total_return=total_return, sharpe=sharpe, max_drawdown=max_dd,
        n_trades=n_trades, win_rate=win_rate, equity_curve=equity_curve,
        information_ratio=ir, sortino_ratio=sr, calmar_ratio=cr,
        max_drawdown_duration=dd_duration, monthly_turnover=monthly_turnover,
        ic_mean=0.0, icir=0.0,
        alpha=ab.get("alpha", 0), beta=ab.get("beta", 0),
        total_commission=total_commission, total_slippage=total_slippage,
        benchmark_return=bm_return, excess_return=excess,
        tracking_error=te, benchmark_max_drawdown=bm_dd,
        annual_win_rate_vs_benchmark=win_rate_bm,
        benchmark_curve=benchmark_curve, benchmark_symbol=benchmark_symbol,
    )


# ---------------------------------------------------------------------------
# Single portfolio mode (default)
# ---------------------------------------------------------------------------

def _run_single(
    factor_data: dict[str, list[FactorRow]],
    opportunities: list[dict],
    rebalance_dates: set[str] | None,
    order_cost: OrderCost | None = None,
    slippage: PriceRelatedSlippage | None = None,
    dividend_proc: DividendProcessor | None = None,
) -> BacktestResult:
    """Single-portfolio backtest with optional rebalance frequency.

    Optimized: iterates per unique trading date (not per symbol per date).
    Reduces loop count from N_symbols × N_dates to N_dates.
    """
    opportunities = _filter_rebalance_dates(opportunities, rebalance_dates)
    # Filter to stocks present in factor_data (signals may reference wider universe)
    sym_set = set(factor_data.keys())
    opportunities = [o for o in opportunities if o["symbol"] in sym_set]

    # ----- Pre-build price matrix: {date: {symbol: close}} -----
    price_snapshot: dict[str, dict[str, float]] = defaultdict(dict)
    for sym, rows in factor_data.items():
        for r in rows:
            price_snapshot[r.timestamp[:10]][sym] = r.close

    # ----- Pre-build factor row index: {date: {symbol: FactorRow}} -----
    factor_row_index: dict[str, dict[str, FactorRow]] = defaultdict(dict)
    for sym, rows in factor_data.items():
        for r in rows:
            factor_row_index[r.timestamp[:10]][sym] = r

    # ----- Signal index keyed by (date, symbol) -----
    sig_index: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for opp in opportunities:
        sig_index[(opp["timestamp"][:10], opp["symbol"])].append(opp)

    # ----- Get sorted unique trading dates -----
    all_dates = sorted(price_snapshot.keys())
    if not all_dates:
        return BacktestResult(0, 0, 0, 0, 0)

    guards = _build_guards()
    symbols = list(factor_data.keys())
    portfolio = PortfolioState(
        cash=cfg.initial_cash,
        positions={s: 0.0 for s in symbols},
        equity=cfg.initial_cash,
    )
    fills: list[Fill] = []
    equity_curve: list[float] = [cfg.initial_cash]
    turnover_records: list[TurnoverRecord] = []
    total_commission: float = 0.0
    total_slippage: float = 0.0
    weights_before: dict[str, float] = {}
    last_prices: dict[str, float] = {}  # forward-fill for suspended stocks

    # Pre-index dividend data by (code, ex_date) for O(1) lookup
    div_by_ex_date: dict[tuple[str, str], list] = defaultdict(list)
    div_by_reg_date: dict[tuple[str, str], list] = defaultdict(list)
    if _HAS_DIVIDEND and dividend_proc:
        for code, divs in dividend_proc._data.items():
            for d in divs:
                div_by_ex_date[(code, d.ex_date)].append(d)
                div_by_reg_date[(code, d.register_date)].append(d)

    # ----- Main loop: one iteration per trading date -----
    for date_key in all_dates:
        prices = price_snapshot[date_key]
        # Forward-fill: suspended stocks keep their last known price
        last_prices.update(prices)
        prices = dict(last_prices)  # use forward-filled snapshot

        # --- Before market: stock dividends (O(1) indexed lookup) ---
        if _HAS_DIVIDEND and dividend_proc:
            for code, pos in list(portfolio.positions.items()):
                if pos <= 0:
                    continue
                for d in div_by_ex_date.get((code, date_key), []):
                    added = pos * d.stk_div
                    if added > 0:
                        portfolio.positions[code] = pos + added

        # --- Turnover snapshot at start of day ---
        weights_after = _current_weights_date(portfolio, prices)
        if weights_before:
            turnover_records.extend(
                _record_turnover(weights_before, weights_after, date_key))
        weights_before = weights_after

        # --- Update equity for all positions at once ---
        positions_value = sum(
            qty * prices.get(s, 0.0)
            for s, qty in portfolio.positions.items()
        )
        portfolio.equity = portfolio.cash + positions_value

        # --- Process signals for this date (all symbols) ---
        for sym, price in prices.items():
            row = factor_row_index.get(date_key, {}).get(sym)
            if row is None:
                continue
            opps = sig_index.get((date_key, sym), [])
            for opp in opps:
                sig = AlphaSignal(
                    symbol=opp["symbol"], timestamp=opp["timestamp"], side=opp["side"],
                    expected_return=opp["expected_return"], confidence=opp["confidence"],
                    model_name=", ".join(opp.get("selected_models", [])),
                    reason=opp.get("reason", ""),
                    score=opp.get("score", 0.0),
                    risk_estimate=opp.get("risk_estimate", 0.01),
                )
                decision = apply_risk_chain(sig, portfolio, {sym: price}, guards)
                if not decision.approved or decision.size <= 0:
                    continue

                size = decision.size
                if sig.side == "buy":
                    # Check: cannot buy at limit-up (price ceiling) or when suspended
                    if row.up_limit > 0 and price >= row.up_limit * 0.999:
                        continue  # stock at limit-up, cannot buy
                    if row.is_suspended:
                        continue  # stock suspended, cannot trade
                    if size * price <= portfolio.cash:
                        portfolio.cash -= size * price
                        portfolio.positions[sym] = portfolio.positions.get(sym, 0) + size
                        fills.append(Fill(sym, date_key + "T00:00:00", "buy", size, price, sig.model_name))
                        tc, ts_ = _apply_fill_commission(
                            portfolio, size, price, True, order_cost, slippage,
                            total_commission, total_slippage)
                        total_commission, total_slippage = tc, ts_
                elif sig.side == "sell":
                    # Check: cannot sell at limit-down (price floor) or when suspended
                    if row.down_limit > 0 and price <= row.down_limit * 1.001:
                        continue  # stock at limit-down, cannot sell
                    if row.is_suspended:
                        continue  # stock suspended, cannot trade
                    qty = min(size, portfolio.positions.get(sym, 0))
                    if qty > 0:
                        portfolio.cash += qty * price
                        portfolio.positions[sym] -= qty
                        fills.append(Fill(sym, date_key + "T00:00:00", "sell", qty, price, sig.model_name))
                        tc, ts_ = _apply_fill_commission(
                            portfolio, qty, price, False, order_cost, slippage,
                            total_commission, total_slippage)
                        total_commission, total_slippage = tc, ts_

        # --- After market: cash dividends (O(1) indexed lookup) ---
        if _HAS_DIVIDEND and dividend_proc:
            for code, pos in list(portfolio.positions.items()):
                if pos <= 0:
                    continue
                for d in div_by_reg_date.get((code, date_key), []):
                    if d.cash_div > 0:
                        portfolio.cash += pos * d.cash_div

        # --- Record end-of-day equity (once per date) ---
        positions_value = sum(
            qty * prices.get(s, 0.0)
            for s, qty in portfolio.positions.items()
        )
        portfolio.equity = portfolio.cash + positions_value
        equity_curve.append(portfolio.equity)

    benchmark_curve = _benchmark_curve_for_dates(
        factor_data, cfg.benchmark_symbol, all_dates, cfg.initial_cash,
    )
    if not benchmark_curve:
        logger.warning("Benchmark %s: no data available, benchmark-relative metrics default to 0",
                       cfg.benchmark_symbol)
    return _compute_result(
        equity_curve, fills, turnover_records, benchmark_curve,
        benchmark_symbol=cfg.benchmark_symbol,
        trading_dates=all_dates,
        total_commission=total_commission, total_slippage=total_slippage,
    )


# ---------------------------------------------------------------------------
# Core-Satellite portfolio mode (opt-in via cfg.portfolio_mode)
# ---------------------------------------------------------------------------

def _run_core_satellite(
    factor_data: dict[str, list[FactorRow]],
    opportunities: list[dict],
    rebalance_dates: set[str] | None,
    order_cost: OrderCost | None = None,
    slippage: PriceRelatedSlippage | None = None,
    dividend_proc: DividendProcessor | None = None,
) -> BacktestResult:
    """Core-Satellite backtest using src/core_allocation.py.

    Rebalance defaults to quarterly when portfolio_mode == "core_satellite"
    and cfg.rebalance_frequency is "daily".
    """
    from src.core_allocation import CoreSatellitePortfolio

    if rebalance_dates is None:
        rebalance_dates = _get_rebalance_dates(cfg.start_date, cfg.end_date, "quarterly")

    csp = CoreSatellitePortfolio(
        core_weight=cfg.core_pct,
        satellite_weight=cfg.satellite_pct,
        max_positions=cfg.max_positions,
        max_position_pct=cfg.max_position_pct,
        max_monthly_turnover=cfg.max_monthly_turnover,
        core_symbol=cfg.core_symbol,
    )

    core_sym = cfg.core_symbol
    satellite_syms = [s for s in factor_data if s != core_sym]
    symbols = list(factor_data.keys())

    portfolio = PortfolioState(
        cash=cfg.initial_cash,
        positions={s: 0.0 for s in symbols},
        equity=cfg.initial_cash,
    )
    fills: list[Fill] = []
    equity_curve: list[float] = [cfg.initial_cash]
    turnover_records: list[TurnoverRecord] = []
    total_commission: float = 0.0
    total_slippage: float = 0.0

    # Index opportunities by date (core-satellite rebalances by date, not bar)
    sig_index: dict[str, list[dict]] = {}
    for opp in opportunities:
        sig_index.setdefault(opp["timestamp"][:10], []).append(opp)

    all_ts = sorted({(r.timestamp, r.symbol)
                     for rows in factor_data.values() for r in rows})
    rebalance_processed: set[str] = set()

    prev_date: str = ""

    for ts, sym in all_ts:
        rows = factor_data.get(sym, [])
        row = next((r for r in rows if r.timestamp == ts), None)
        if row is None:
            continue

        _update_equity(portfolio, factor_data, ts)
        equity_curve.append(portfolio.equity)

        date_key = ts[:10]

        # --- Daily boundary: before_market / after_market ---
        if date_key != prev_date:
            if prev_date and _HAS_DIVIDEND and dividend_proc:
                pos_dict = _dividend_positions_dict(portfolio)
                cash_new, _ = dividend_proc.process_after_market(
                    prev_date, pos_dict, portfolio.cash)
                portfolio.cash = cash_new
                _sync_positions_from_dividend(portfolio, pos_dict)

            if _HAS_DIVIDEND and dividend_proc:
                pos_dict = _dividend_positions_dict(portfolio)
                dividend_proc.process_before_market(date_key, pos_dict)
                _sync_positions_from_dividend(portfolio, pos_dict)

            prev_date = date_key

        if date_key not in rebalance_dates or date_key in rebalance_processed:
            continue
        rebalance_processed.add(date_key)

        # --- Build core price bars ---
        core_data = factor_data.get(core_sym, [])
        core_bars = [
            Bar(symbol=core_sym, timestamp=r.timestamp,
                open=r.close, high=r.close, low=r.close, close=r.close,
                volume=r.volume)
            for r in core_data if r.timestamp <= ts
        ]

        # --- Build satellite signals for this date ---
        date_opps = sig_index.get(date_key, [])
        satellite_signals = [
            AlphaSignal(
                symbol=opp["symbol"], timestamp=opp["timestamp"],
                side=opp.get("side", "buy"),
                expected_return=opp["expected_return"],
                confidence=opp["confidence"],
                model_name=", ".join(opp.get("selected_models", [])),
                reason=opp.get("reason", ""),
                score=opp.get("score", 0.0),
                risk_estimate=opp.get("risk_estimate", 0.01),
            )
            for opp in date_opps if opp["symbol"] in satellite_syms
        ]

        # --- Snapshot before rebalance ---
        weights_before = _current_weights(portfolio, factor_data, ts)

        # --- Compute targets and trade list ---
        csp.rebalance(core_bars, satellite_signals)
        trades = csp.get_trade_list(weights_before)

        # --- Execute trades ---
        for trade in trades:
            price = _price_at(factor_data, trade.symbol, ts)
            if price <= 0:
                continue
            notional = trade.weight * portfolio.equity
            size = notional / price
            if trade.side == "buy":
                if size * price <= portfolio.cash:
                    portfolio.cash -= size * price
                    portfolio.positions[trade.symbol] = (
                        portfolio.positions.get(trade.symbol, 0) + size)
                    fills.append(Fill(trade.symbol, ts, "buy", size, price, trade.reason))
                    tc, ts_ = _apply_fill_commission(
                        portfolio, size, price, True, order_cost, slippage,
                        total_commission, total_slippage)
                    total_commission, total_slippage = tc, ts_
            else:  # sell
                qty = portfolio.positions.get(trade.symbol, 0)
                if qty > 0:
                    sell_qty = min(notional / price, qty)
                    portfolio.cash += sell_qty * price
                    portfolio.positions[trade.symbol] -= sell_qty
                    fills.append(Fill(trade.symbol, ts, "sell", sell_qty, price, trade.reason))
                    tc, ts_ = _apply_fill_commission(
                        portfolio, sell_qty, price, False, order_cost, slippage,
                        total_commission, total_slippage)
                    total_commission, total_slippage = tc, ts_

        # --- Record turnover ---
        weights_after = _current_weights(portfolio, factor_data, ts)
        turnover_records.extend(
            _record_turnover(weights_before, weights_after, date_key))

    # Close out final period after_market
    if prev_date and _HAS_DIVIDEND and dividend_proc:
        pos_dict = _dividend_positions_dict(portfolio)
        cash_new, _ = dividend_proc.process_after_market(
            prev_date, pos_dict, portfolio.cash)
        portfolio.cash = cash_new
        _sync_positions_from_dividend(portfolio, pos_dict)

    # CS mode: equity_curve is per-bar; extract daily equity for benchmark alignment
    date_to_equity: dict[str, float] = {}
    for (ts, _), eq in zip(all_ts, equity_curve[1:]):
        date_to_equity[ts[:10]] = eq
    unique_dates = sorted(date_to_equity.keys())
    daily_equity = [cfg.initial_cash] + [date_to_equity[d] for d in unique_dates]

    benchmark_curve = _benchmark_curve_for_dates(
        factor_data, cfg.benchmark_symbol, unique_dates, cfg.initial_cash,
    )
    if not benchmark_curve:
        logger.warning("Benchmark %s: no data available, benchmark-relative metrics default to 0",
                       cfg.benchmark_symbol)

    result = _compute_result(
        daily_equity, fills, turnover_records, benchmark_curve,
        benchmark_symbol=cfg.benchmark_symbol,
        trading_dates=unique_dates,
        total_commission=total_commission, total_slippage=total_slippage,
    )
    # Restore full per-bar equity curve in result
    result.equity_curve = equity_curve
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_backtest(
    factor_data: dict[str, list[FactorRow]],
    opportunities: list[dict],
    benchmark_returns: list[float] | None = None,
) -> BacktestResult:
    """事件驱动回测。

    Config-driven behaviour:
    - cfg.rebalance_frequency: "daily" (default) | "monthly" | "quarterly"
    - cfg.portfolio_mode:     "single" (default)  | "core_satellite"

    Args:
        factor_data: {symbol: [FactorRow]} factor rows per symbol.
        opportunities: aggregated signal dicts.
        benchmark_returns: optional pre-computed benchmark daily returns.
    """
    global _price_cache, _data_cache
    _price_cache = _build_price_cache(factor_data)
    _data_cache = _build_data_cache(factor_data)

    # Commission models
    if _HAS_COMMISSION:
        order_cost = OrderCost(
            open_commission=0.0003,
            close_commission=0.0003,
            open_tax=0.0,
            close_tax=0.001,
            min_commission=5.0,
        )
        slippage = PriceRelatedSlippage(value=0.001)
    else:
        order_cost, slippage = None, None

    # Dividend processor
    dividend_proc = _load_dividend_processor()

    logger.info("mode=%s rebalance=%s benchmark=%s commission=%s dividend=%s",
                cfg.portfolio_mode, cfg.rebalance_frequency, cfg.benchmark_symbol,
                _HAS_COMMISSION, _HAS_DIVIDEND and dividend_proc is not None)

    # Bias detection runs once at start
    _run_bias_checks(factor_data)

    rebalance_dates = _get_rebalance_dates(
        cfg.start_date, cfg.end_date, cfg.rebalance_frequency)

    if cfg.portfolio_mode == "core_satellite":
        return _run_core_satellite(
            factor_data, opportunities, rebalance_dates,
            order_cost=order_cost, slippage=slippage, dividend_proc=dividend_proc,
        )
    return _run_single(
        factor_data, opportunities, rebalance_dates,
        order_cost=order_cost, slippage=slippage, dividend_proc=dividend_proc,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    factor_dir = Path(cfg.data_dir) / "factors"
    symbols = discover_symbols(str(factor_dir)) or cfg.symbols
    symbols = SectorUniverse.from_config(cfg).apply(symbols)
    signal_path = Path(cfg.data_dir) / "signals" / "all.jsonl"

    factor_data = {
        sym: read_data(str(factor_dir / f"{sym.replace('.', '_')}.jsonl"), FactorRow)
        for sym in symbols
    }
    opportunities = read_data(str(signal_path))

    result = run_backtest(factor_data, opportunities)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(str(out_dir / "result.jsonl"), [{
        "total_return": result.total_return,
        "sharpe": result.sharpe,
        "max_drawdown": result.max_drawdown,
        "n_trades": result.n_trades,
        "win_rate": result.win_rate,
        "information_ratio": result.information_ratio,
        "sortino_ratio": result.sortino_ratio,
        "calmar_ratio": result.calmar_ratio,
        "max_drawdown_duration": result.max_drawdown_duration,
        "monthly_turnover": result.monthly_turnover,
        "ic_mean": result.ic_mean,
        "icir": result.icir,
        "alpha": result.alpha,
        "beta": result.beta,
        "total_commission": result.total_commission,
        "total_slippage": result.total_slippage,
        "benchmark_return": result.benchmark_return,
        "excess_return": result.excess_return,
        "tracking_error": result.tracking_error,
        "benchmark_max_drawdown": result.benchmark_max_drawdown,
        "annual_win_rate_vs_benchmark": result.annual_win_rate_vs_benchmark,
        "benchmark_symbol": result.benchmark_symbol,
    }])

    print(f"\n[06_backtest] {result.summary()}")
    print(f"  IR={result.information_ratio:.2f}  Sortino={result.sortino_ratio:.2f}  "
          f"Calmar={result.calmar_ratio:.2f}  MaxDD_dur={result.max_drawdown_duration}")
    print(f"  Turnover(monthly)={result.monthly_turnover:.4f}  "
          f"Alpha={result.alpha:.4f}  Beta={result.beta:.2f}")
    print(f"  Commission={result.total_commission:.2f}  Slippage={result.total_slippage:.2f}")
    print(f"  Benchmark={result.benchmark_symbol}  BM_Return={result.benchmark_return:.2%}  "
          f"Excess={result.excess_return:.2%}  TE(ann)={result.tracking_error:.2%}")
    print(f"  BM_MaxDD={result.benchmark_max_drawdown:.2%}  "
          f"Strat_MaxDD={result.max_drawdown:.2%}  "
          f"AnnualWinRate={result.annual_win_rate_vs_benchmark:.0%}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
