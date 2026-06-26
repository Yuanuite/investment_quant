"""Step 4: 分层决策信号生成。Layer 1 价值门控 → 候选池 → Layer 2 量价择时。"""
import sys, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import FactorRow, AlphaSignal, write_jsonl, read_data, discover_symbols
from sop.industry import SectorUniverse
from alphas.momentum import MomentumAlpha
from alphas.mean_reversion import MeanReversionAlpha
from alphas.aggregator import AlphaAggregator

logger = logging.getLogger("04_signals")

# —— Layer 1: 价值/质量因子（月度刷新候选池）——
VALUE_ALPHAS: list = []

# —— Layer 2: 日K量价因子（每日择时）——
TIMING_ALPHAS = [MomentumAlpha(), MeanReversionAlpha()]

# -- 条件导入：基本面因子类 --
try:
    from alphas.fundamental import (
        ROEChangeAlpha, ROEQoQAlpha,
        ValuationQuantileAlpha, QualityCompositeAlpha, ValueGateAlpha,
    )
    _FUNDAMENTAL_AVAILABLE = True
except ImportError:
    _FUNDAMENTAL_AVAILABLE = False

# -- 条件导入：TreeAlpha --
try:
    from alphas.tree_alpha import TreeAlpha
    _TREE_AVAILABLE = True
except ImportError:
    _TREE_AVAILABLE = False

_WEIGHTS = cfg.alpha_weights
if _FUNDAMENTAL_AVAILABLE:
    # 价值因子（Layer 1）
    if "value_gate" in _WEIGHTS:
        VALUE_ALPHAS.append(ValueGateAlpha())
    if "valuation_quantile" in _WEIGHTS:
        VALUE_ALPHAS.append(ValuationQuantileAlpha())
    if "quality_composite" in _WEIGHTS:
        VALUE_ALPHAS.append(QualityCompositeAlpha())
    # ROE 变化因子也可加入 Layer 1 辅助判断
    if "roe_change" in _WEIGHTS:
        VALUE_ALPHAS.append(ROEChangeAlpha())
    if "roe_qoq" in _WEIGHTS:
        VALUE_ALPHAS.append(ROEQoQAlpha())
if _TREE_AVAILABLE and "tree" in _WEIGHTS:
    TIMING_ALPHAS.append(TreeAlpha())


# ---------------------------------------------------------------------------
# 候选池构建（Layer 1：月度/季度刷新）
# ---------------------------------------------------------------------------

def _build_universe(
    factor_data: dict[str, list[FactorRow]],
    universe_date: str,
) -> dict[str, str]:
    """运行价值因子，输出可投候选池 {symbol: tier}。

    tier 取值: "gold" | "silver" | ""（不在候选池）。
    仅返回 tier 非空的标的。
    """
    universe: dict[str, str] = {}
    if not VALUE_ALPHAS:
        return universe

    for sym, rows in factor_data.items():
        # 取该日期之前的最新一条 FactorRow
        candidates = [r for r in rows if r.timestamp[:10] <= universe_date]
        if not candidates:
            continue
        row = candidates[-1]

        best_tier = ""
        best_score = 0.0

        for alpha in VALUE_ALPHAS:
            try:
                sig = alpha.generate(row, candidates)
            except Exception:
                continue
            if sig is None or sig.side != "buy":
                continue
            # 从 reason 中解析 tier
            reason = sig.reason or ""
            if reason.startswith("tier:"):
                tier = reason.split("_")[0].replace("tier:", "")
                if tier in ("gold", "silver") and sig.score > best_score:
                    best_tier = tier
                    best_score = sig.score
            elif sig.score > best_score:
                best_tier = "silver"
                best_score = sig.score

        if best_tier:
            universe[sym] = best_tier

    return universe


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    factor_dir = Path(cfg.data_dir) / "factors"
    symbols = discover_symbols(str(factor_dir)) or cfg.symbols
    symbols = SectorUniverse.from_config(cfg).apply(symbols)
    out_dir = Path(cfg.data_dir) / "signals"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载全部因子数据（用于候选池构建 + 择时）
    factor_data: dict[str, list[FactorRow]] = {}
    for sym in symbols:
        rows = read_data(str(factor_dir / f"{sym.replace('.', '_')}.jsonl"), FactorRow)
        if rows:
            factor_data[sym] = rows

    # 收集全部交易日
    all_dates = sorted({r.timestamp[:10]
                        for rows in factor_data.values() for r in rows})
    if not all_dates:
        print("[04_signals] 无数据")
        return

    # 确定候选池刷新日期（每月首个交易日）
    universe_refresh_dates: set[str] = set()
    current_month = ""
    for d in all_dates:
        m = d[:7]
        if m != current_month:
            universe_refresh_dates.add(d)
            current_month = m

    # 聚合器（仅用于 Layer 2 量价择时）
    aggregator = AlphaAggregator(TIMING_ALPHAS, weights={
        k: v for k, v in cfg.alpha_weights.items()
        if k not in ("value_gate", "valuation_quantile", "quality_composite",
                      "roe_change", "roe_qoq")
    })
    window_size = cfg.sma_periods[1] + 10

    universe: dict[str, str] = {}
    all_opps: list[dict] = []
    universe_log: list[dict] = []

    for date_idx, date_key in enumerate(all_dates):
        # —— Step 1: 月度刷新候选池 ——
        if date_key in universe_refresh_dates:
            new_universe = _build_universe(factor_data, date_key)
            if new_universe:
                universe = new_universe
                logger.info("Universe refresh %s: %d stocks (gold=%d silver=%d)",
                            date_key, len(universe),
                            sum(1 for t in universe.values() if t == "gold"),
                            sum(1 for t in universe.values() if t == "silver"))
            universe_log.append({
                "date": date_key,
                "universe": list(universe.keys()),
                "tiers": dict(universe),
                "n_gold": sum(1 for t in universe.values() if t == "gold"),
                "n_silver": sum(1 for t in universe.values() if t == "silver"),
            })

        if not universe:
            continue

        # —— Step 2: 每日量价择时（仅候选池内标的）——
        for sym, tier in universe.items():
            rows = factor_data.get(sym, [])
            if not rows:
                continue

            # 找到该日期的 FactorRow
            row = next((r for r in rows if r.timestamp[:10] == date_key), None)
            if row is None:
                continue

            # 动态交叉检查：该标的是否处于可交易状态
            if row.is_suspended:
                continue
            if row.up_limit > 0 and row.close >= row.up_limit * 0.999:
                continue  # 涨停板，无法买入
            if row.down_limit > 0 and row.close <= row.down_limit * 1.001:
                continue  # 跌停板，无法卖出

            # 构建历史窗口
            row_idx = rows.index(row)
            history = rows[max(0, row_idx - window_size): row_idx + 1]

            opp = aggregator.evaluate(row, history)
            if opp is None:
                continue

            opp_dict = opp.to_dict()
            opp_dict["value_tier"] = tier  # 透传 tier 到下游
            all_opps.append(opp_dict)

    # 输出
    write_jsonl(str(out_dir / "all.jsonl"), all_opps)
    write_jsonl(str(out_dir / "investment_universe.jsonl"), universe_log)
    print(f"[04_signals] universe refreshes: {len(universe_log)}  "
          f"signals: {len(all_opps)}")
    if universe_log:
        last = universe_log[-1]
        print(f"[04_signals] final universe: {len(last['universe'])} stocks "
              f"(gold={last['n_gold']} silver={last['n_silver']})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
