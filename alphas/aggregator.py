"""Alpha 聚合器：将多个 Alpha 模型输出融合为统一排序的交易机会。"""
from __future__ import annotations
from dataclasses import dataclass, field
from sop.schemas import FactorRow, AlphaSignal
from sop.regime import MarketRegime, classify_regime
from alphas.base import BaseAlpha


@dataclass
class AggregatedOpportunity:
    symbol: str
    timestamp: str
    side: str
    expected_return: float
    confidence: float
    alpha_score: float
    regime: MarketRegime
    selected_models: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "timestamp": self.timestamp, "side": self.side,
            "expected_return": self.expected_return, "confidence": self.confidence,
            "alpha_score": self.alpha_score, "regime": self.regime.primary,
            "selected_models": self.selected_models, "reason": self.reason,
        }


class AlphaAggregator:
    """融合层：regime 感知 + 绩效动态加权 + 波动率惩罚。"""

    def __init__(
        self,
        alphas: list[BaseAlpha],
        weights: dict[str, float] | None = None,
        *,
        min_confidence: float = 0.3,
        min_score: float = 0.01,
    ):
        self.alphas = alphas
        self.weights = weights or {a.name: 1.0 for a in alphas}
        self.min_confidence = min_confidence
        self.min_score = min_score
        self._performance: dict[str, float] = {a.name: 1.0 for a in alphas}  # EWMA pnl tracker

    # Regime → which alpha types work best (from Sopotek's regime_boost logic)
    REGIME_ALPHA_MAP = {
        "TRENDING": {"momentum", "trend"},
        "MEAN_REVERTING": {"mean_reversion", "stat_arb"},
        "HIGH_VOLATILITY": {"momentum"},
        "LOW_LIQUIDITY": {"mean_reversion"},
    }

    def _regime_boost(self, alpha_name: str, regime: MarketRegime) -> float:
        favored = self.REGIME_ALPHA_MAP.get(regime.primary, set())
        return 1.3 if alpha_name in favored else 0.7

    def _performance_weight(self, alpha_name: str) -> float:
        return max(0.3, min(1.5, self._performance.get(alpha_name, 1.0)))

    def evaluate(
        self, row: FactorRow, history: list[FactorRow]
    ) -> AggregatedOpportunity | None:
        regime = classify_regime(history)
        buy_signals, sell_signals = [], []

        for alpha in self.alphas:
            if self.weights.get(alpha.name, 0) <= 0:
                continue
            sig = alpha.generate(row, history)
            if sig is None:
                continue

            # 加权：regime * performance * base_weight
            w = (
                sig.score
                * self._regime_boost(alpha.name, regime)
                * self._performance_weight(alpha.name)
                * self.weights[alpha.name]
            )
            sig.score = w  # 覆盖原始 score
            (buy_signals if sig.side == "buy" else sell_signals).append(sig)

        # 多空阵营投票：选加权得分更高的一方
        buy_total = sum(s.score for s in buy_signals)
        sell_total = sum(s.score for s in sell_signals)

        if buy_total > sell_total and buy_signals:
            selected = buy_signals
            side = "buy"
        elif sell_total > 0:
            selected = sell_signals
            side = "sell"
        else:
            return None

        total_w = sum(s.score for s in selected)
        if total_w <= 0:
            return None

        expected_return = sum(s.score * s.expected_return for s in selected) / total_w
        confidence = sum(s.score * s.confidence for s in selected) / total_w
        alpha_score = abs(expected_return) * confidence / sum(abs(s.risk_estimate) for s in selected) if selected else 0

        if confidence < self.min_confidence or alpha_score < self.min_score:
            return None

        return AggregatedOpportunity(
            symbol=row.symbol,
            timestamp=row.timestamp,
            side=side,
            expected_return=expected_return,
            confidence=confidence,
            alpha_score=alpha_score,
            regime=regime,
            selected_models=[s.model_name for s in selected],
            reason="; ".join(s.reason for s in selected[:2] if s.reason),
        )

    def record_outcome(self, model_name: str, pnl: float) -> None:
        """反馈更新：EWMA 追踪各模型实际盈亏表现。"""
        decay = 0.1
        prev = self._performance.get(model_name, 1.0)
        self._performance[model_name] = (1 - decay) * prev + decay * (1.0 + pnl * 5)
