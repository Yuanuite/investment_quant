"""Step 5: 风控门控。动态仓位上限 + 串行风控链。

根据信号的 value_tier 自动选择仓位上限：
  gold   → tier_gold_max_pct (默认 15%)
  silver → tier_silver_max_pct (默认 10%)
  无 tier → tier_none_max_pct (默认 5%)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import AlphaSignal, PortfolioState, RiskDecision, write_jsonl, read_data
from risk import PositionSizer, MaxPositionsGuard, MaxDrawdownGuard, apply_risk_chain


def _get_max_pct(value_tier: str) -> float:
    """根据价值分层返回仓位上限。"""
    v = cfg.value
    if value_tier == "gold":
        return v.tier_gold_max_pct
    elif value_tier == "silver":
        return v.tier_silver_max_pct
    return v.tier_none_max_pct


def main():
    signal_dir = Path(cfg.data_dir) / "signals"
    out_dir = Path(cfg.data_dir) / "approved"
    out_dir.mkdir(parents=True, exist_ok=True)

    opportunities = read_data(str(signal_dir / "all.jsonl"))

    portfolio = PortfolioState(cash=cfg.initial_cash, positions={}, equity=cfg.initial_cash)
    approved, rejected = [], []
    tier_counts: dict[str, int] = {"gold": 0, "silver": 0, "none": 0}

    for opp in opportunities:
        value_tier = opp.get("value_tier", "")
        max_pct = _get_max_pct(value_tier)

        sig = AlphaSignal(
            symbol=opp["symbol"], timestamp=opp["timestamp"], side=opp["side"],
            expected_return=opp["expected_return"], confidence=opp["confidence"],
            model_name=", ".join(opp.get("selected_models", [])),
            reason=opp.get("reason", ""),
        )
        # 动态仓位上限：根据 value_tier 选择 PositionSizer
        guards = [
            PositionSizer(max_pct),
            MaxPositionsGuard(cfg.max_positions),
            MaxDrawdownGuard(cfg.max_drawdown_pct, cfg.initial_cash),
        ]
        decision = apply_risk_chain(sig, portfolio, {sig.symbol: 100.0}, guards)
        (approved if decision.approved else rejected).append(decision)
        if decision.approved:
            tier_key = value_tier if value_tier in ("gold", "silver") else "none"
            tier_counts[tier_key] += 1

    write_jsonl(str(out_dir / "approved.jsonl"), [d for d in approved])
    write_jsonl(str(out_dir / "rejected.jsonl"), [d for d in rejected])
    print(f"[05_risk] {len(approved)} approved / {len(rejected)} rejected")
    print(f"[05_risk] tiers: gold={tier_counts['gold']} "
          f"silver={tier_counts['silver']} none={tier_counts['none']}")
    for d in rejected[:3]:
        print(f"  ✗ {d.symbol} {d.reason}")
    for d in approved[:3]:
        print(f"  ✓ {d.symbol} size={d.size:.2f}")


if __name__ == "__main__":
    main()
