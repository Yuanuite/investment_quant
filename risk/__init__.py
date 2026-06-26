"""风控模块：独立于信号生成，对所有策略统一生效。"""
from __future__ import annotations
from abc import ABC, abstractmethod
from sop.schemas import AlphaSignal, PortfolioState, RiskDecision


class BaseRiskGuard(ABC):
    name: str = "base"

    @abstractmethod
    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, float]) -> RiskDecision:
        ...


try:
    from risk.execution_guards import LotRoundingGuard, PriceLimitGuard, DelistGuard, SuspensionGuard
except ImportError:
    class _NoopGuard(BaseRiskGuard):
        name = "noop"
        def check(self, signal, portfolio, prices):
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "guard_not_loaded")
    LotRoundingGuard = PriceLimitGuard = DelistGuard = SuspensionGuard = _NoopGuard


class PositionSizer(BaseRiskGuard):
    """固定比例仓位计算。"""
    name = "position_sizer"

    def __init__(self, max_pct: float = 0.10):
        self.max_pct = max_pct

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, float]) -> RiskDecision:
        price = prices.get(signal.symbol, 0)
        if price <= 0 or portfolio.equity <= 0:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0, "invalid_price_or_equity")
        max_value = portfolio.equity * self.max_pct * signal.confidence
        size = max_value / price
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, size, f"size={size:.2f}")


class MaxPositionsGuard(BaseRiskGuard):
    """持仓数量上限。"""
    name = "max_positions"

    def __init__(self, max_positions: int = 5):
        self.max_positions = max_positions

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, float]) -> RiskDecision:
        current_count = sum(1 for v in portfolio.positions.values() if v > 0)
        if signal.side == "buy" and current_count >= self.max_positions:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0, "max_positions_reached")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")


class MaxDrawdownGuard(BaseRiskGuard):
    """最大回撤硬止损。"""
    name = "max_drawdown"

    def __init__(self, max_dd_pct: float = 0.20, initial_capital: float = 100_000.0):
        self.max_dd_pct = max_dd_pct
        self.peak = initial_capital

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, float]) -> RiskDecision:
        self.peak = max(self.peak, portfolio.equity)
        dd = (self.peak - portfolio.equity) / self.peak if self.peak > 0 else 0
        if dd >= self.max_dd_pct:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0, f"max_drawdown={dd:.2%}")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")


class TurnoverGuard(BaseRiskGuard):
    """月度换手率上限：跟踪每月的仓位变动，超过阈值则拒绝买入信号。"""
    name = "turnover"

    def __init__(self, max_monthly_turnover: float = 0.40):
        self.max_monthly_turnover = max_monthly_turnover
        self._monthly_changes: dict[str, float] = {}

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, float]) -> RiskDecision:
        price = prices.get(signal.symbol, 0)
        if price <= 0 or portfolio.equity <= 0:
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")
        month_key = signal.timestamp[:7]
        current_monthly = self._monthly_changes.get(month_key, 0.0)
        current_weight = (portfolio.positions.get(signal.symbol, 0) * price) / portfolio.equity
        if signal.side == "buy":
            target_weight = 0.10 * signal.confidence
            turnover_contribution = abs(target_weight - current_weight)
        elif signal.side == "sell":
            turnover_contribution = current_weight
        else:
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")
        if current_monthly + turnover_contribution > self.max_monthly_turnover:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                f"monthly_turnover={current_monthly + turnover_contribution:.2%} > {self.max_monthly_turnover:.0%}")
        self._monthly_changes[month_key] = current_monthly + turnover_contribution
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")


class SinglePositionGuard(BaseRiskGuard):
    """单票仓位上限：拒绝会使单一持仓占比超过 max_single_pct 的买入信号。"""
    name = "single_position"

    def __init__(self, max_single_pct: float = 0.15):
        self.max_single_pct = max_single_pct

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, float]) -> RiskDecision:
        price = prices.get(signal.symbol, 0)
        if price <= 0 or portfolio.equity <= 0:
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")
        if signal.side != "buy":
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")
        current_shares = portfolio.positions.get(signal.symbol, 0)
        current_weight = (current_shares * price) / portfolio.equity
        estimated_new_shares = (portfolio.equity * 0.10 * signal.confidence) / price
        new_weight = ((current_shares + estimated_new_shares) * price) / portfolio.equity
        if new_weight > self.max_single_pct:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                f"single_position={new_weight:.2%} > {self.max_single_pct:.0%}")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "ok")


def apply_risk_chain(
    signal: AlphaSignal,
    portfolio: PortfolioState,
    prices: dict[str, float],
    guards: list[BaseRiskGuard],
) -> RiskDecision:
    """串行应用风控链：全部通过才放行。第一个否决即止。"""
    current_size = 1.0
    for g in guards:
        decision = g.check(signal, portfolio, prices)
        if not decision.approved:
            return decision
        if g.name == "position_sizer":
            current_size = decision.size
    return RiskDecision(signal.symbol, signal.timestamp, signal, True, current_size, "all_guards_passed")


def build_default_chain() -> list[BaseRiskGuard]:
    """返回推荐的默认风控链。

    执行层守卫（前置）→ 仓位计算 → 执行层守卫（后置）→ 风控约束。
    """
    return [
        SuspensionGuard(),
        PriceLimitGuard(),
        DelistGuard(),
        PositionSizer(),
        LotRoundingGuard(),
        MaxPositionsGuard(),
        MaxDrawdownGuard(),
        TurnoverGuard(),
        SinglePositionGuard(),
    ]
