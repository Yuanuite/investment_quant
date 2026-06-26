from __future__ import annotations
from alphas.base import BaseAlpha
from sop.schemas import FactorRow, AlphaSignal


class MomentumAlpha(BaseAlpha):
    """SMA 金叉 / 死叉。"""
    name = "momentum"

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        if row.sma_20 <= 0 or row.sma_60 <= 0:
            return None
        prev = history[-2] if len(history) >= 2 else None
        if prev is None or prev.sma_20 <= 0 or prev.sma_60 <= 0:
            return None

        risk = max(row.volatility_20, 0.005)
        eret, conf = 0.0, 0.0
        reason = ""

        if prev.sma_20 <= prev.sma_60 and row.sma_20 > row.sma_60:
            eret, conf = 0.02, 0.6
            reason = "sma_cross_up"
        elif prev.sma_20 >= prev.sma_60 and row.sma_20 < row.sma_60:
            eret, conf = -0.02, 0.6
            reason = "sma_cross_down"
        else:
            return None

        score = (abs(eret) / risk) * conf
        return AlphaSignal(row.symbol, row.timestamp, "buy" if eret > 0 else "sell",
                           eret, conf, self.name, reason, score=score, risk_estimate=risk)
