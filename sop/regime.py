"""市场状态分类引擎。纯函数：给定因子窗口，输出当前 regime 标签。"""
from __future__ import annotations
from dataclasses import dataclass
from sop.schemas import FactorRow


@dataclass
class MarketRegime:
    primary: str = "UNKNOWN"       # "TRENDING" | "MEAN_REVERTING" | "HIGH_VOLATILITY" | "LOW_LIQUIDITY"
    adx: float = 0.0               # 简化趋势强度 (SMA 距离)
    volatility: float = 0.0        # 归一化波动率
    rsi: float = 50.0

    def is_trending(self) -> bool:
        return self.primary == "TRENDING"

    def is_mean_reverting(self) -> bool:
        return self.primary == "MEAN_REVERTING"


def classify_regime(history: list[FactorRow], lookback: int = 20) -> MarketRegime:
    """基于最近 lookback 条因子行判断市场状态。纯函数，无副作用。"""
    if not history:
        return MarketRegime()

    recent = history[-lookback:] if len(history) >= lookback else history
    now = recent[-1]

    # 趋势强度：SMA20 与 SMA60 的距离 / SMA60
    adx = abs(now.sma_20 - now.sma_60) / now.sma_60 if now.sma_60 > 0 else 0

    # 波动率
    vol = now.volatility_20

    # RSI
    rsi = now.rsi_14

    # 成交量萎缩度
    avg_vol = sum(r.volume for r in recent) / len(recent) if recent else now.volume
    vol_ratio = now.volume / avg_vol if avg_vol > 0 else 1.0

    # 分类逻辑
    if vol > 0.03:
        primary = "HIGH_VOLATILITY"
    elif vol_ratio < 0.5:
        primary = "LOW_LIQUIDITY"
    elif adx > 0.03:
        primary = "TRENDING"
    elif 30 < rsi < 70:
        primary = "MEAN_REVERTING"
    else:
        primary = "TRENDING" if adx > 0.015 else "MEAN_REVERTING"

    return MarketRegime(primary=primary, adx=adx, volatility=vol, rsi=rsi)
