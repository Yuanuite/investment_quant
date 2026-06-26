from __future__ import annotations
from alphas.base import BaseAlpha
from sop.schemas import FactorRow, AlphaSignal


class MeanReversionAlpha(BaseAlpha):
    """价格触及布林带下轨买入，触及上轨卖出。"""
    name = "mean_reversion"

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        if row.bb_lower <= 0 or row.bb_upper <= 0:
            return None
        risk = max(row.volatility_20, 0.005)
        eret, conf = 0.0, 0.0
        reason = ""

        if row.close <= row.bb_lower:
            eret, conf = 0.015, 0.5
            reason = "touch_bb_lower"
        elif row.close >= row.bb_upper:
            eret, conf = -0.015, 0.5
            reason = "touch_bb_upper"
        else:
            return None

        score = (abs(eret) / risk) * conf
        return AlphaSignal(row.symbol, row.timestamp, "buy" if eret > 0 else "sell",
                           eret, conf, self.name, reason, score=score, risk_estimate=risk)
