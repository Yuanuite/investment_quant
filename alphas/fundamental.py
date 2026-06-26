"""基本面因子 Alpha：ROE 变化、估值分位、质量综合。

所有 Alpha 实现 BaseAlpha，通过 FactorRow.extra dict 读取基本面数据。
extra 中的字段由 03_features.py 的 merge_fundamental() 写入（point-in-time）。
"""
from __future__ import annotations
import logging, math
from statistics import mean, stdev
from datetime import datetime

from alphas.base import BaseAlpha
from sop.schemas import AlphaSignal, FactorRow

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get(row: FactorRow, key: str, default: float = 0.0) -> float:
    """从 FactorRow.extra 安全读取基本面字段。"""
    return row.extra.get(key, default)


def _percentile(values: list[float], v: float) -> float:
    """0-1 percentile rank of v in values."""
    n = len(values)
    if n == 0:
        return 0.5
    return sum(1 for x in values if x < v) / n


def _find_prior(
    row: FactorRow, history: list[FactorRow]
) -> FactorRow | None:
    """找同 symbol 且 report_period 不同的最近一条历史记录。"""
    cur_rp = _get(row, "report_period")
    for h in reversed(history):
        if h.symbol == row.symbol:
            h_rp = _get(h, "report_period")
            if h_rp and h_rp != cur_rp and _get(h, "roe"):
                return h
    return None


def _find_prior_qoq(
    row: FactorRow, history: list[FactorRow]
) -> FactorRow | None:
    """找同 symbol 上一季度（report_period 差 80-130 天）的记录。"""
    cur_rp = int(_get(row, "report_period"))
    if cur_rp < 10000000:
        return _find_prior(row, history)  # 无 report_period 时降级
    cur_dt = datetime.strptime(str(cur_rp), "%Y%m%d")
    for h in reversed(history):
        if h.symbol != row.symbol:
            continue
        h_rp = int(_get(h, "report_period"))
        if h_rp < 10000000 or h_rp == cur_rp:
            continue
        try:
            h_dt = datetime.strptime(str(h_rp), "%Y%m%d")
        except ValueError:
            continue
        gap = abs((cur_dt - h_dt).days)
        if 80 <= gap <= 130 and _get(h, "roe"):
            return h
    # 降级：找任意不同 report_period 的
    return _find_prior(row, history)


# ---------------------------------------------------------------------------
# ROEChangeAlpha — ROE YoY 变化
# ---------------------------------------------------------------------------

class ROEChangeAlpha(BaseAlpha):
    """ROE YoY Change Alpha.

    (a) 经济逻辑：ROE 同比改善 → 竞争优势增强 → 分析师盈利上调 → 股价漂移。
    (b) 预期方向：ROE 上升 → buy；ROE 下降 → sell。效应量级约 2-3bp/pp。
    (c) 已知失效模式：一次性项目扭曲、金融行业不适用、周期股顶部反指。
    """
    name = "roe_change"

    def __init__(self, min_history: int = 4, min_abs_roe: float = 0.01,
                 signal_scale: float = 0.025):
        self.min_history = min_history
        self.min_abs_roe = min_abs_roe
        self.signal_scale = signal_scale

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        roe = _get(row, "roe")
        if not roe or abs(roe) < self.min_abs_roe:
            return None
        if len(history) < self.min_history:
            return None

        prior = _find_prior(row, history)
        if prior is None:
            return None
        prior_roe = _get(prior, "roe")
        if not prior_roe or abs(prior_roe) < self.min_abs_roe:
            return None

        delta = roe - prior_roe
        norm_delta = delta / max(abs(prior_roe), 0.01)
        norm_delta = max(-2.0, min(2.0, norm_delta))
        if abs(norm_delta) < 0.005:
            return None

        expected_return = norm_delta * self.signal_scale
        confidence = min(abs(norm_delta) * 1.5, 0.75)
        side = "buy" if expected_return > 0 else "sell"

        return AlphaSignal(
            symbol=row.symbol, timestamp=row.timestamp, side=side,
            expected_return=expected_return, confidence=confidence,
            model_name=self.name, reason=f"roe_delta_{delta:+.4f}",
            score=abs(expected_return) * confidence, risk_estimate=0.02,
        )


# ---------------------------------------------------------------------------
# ROEQoQAlpha — ROE 环比增速
# ---------------------------------------------------------------------------

class ROEQoQAlpha(BaseAlpha):
    """ROE QoQ Alpha.

    (a) 经济逻辑：ROE 环比变化捕捉盈利的边际加速度，比同比早 1-2 个季度
        发现拐点。市场对盈利拐点的反应存在保守性偏差。
    (b) 预期方向：ROE 环比加速 → buy；环比减速 → sell。
    (c) 已知失效模式：Q2/Q4 季报真空期信号陈旧、金融行业噪声、周期顶部反指。
    """
    name = "roe_qoq"

    def __init__(self, min_history: int = 4, min_abs_roe: float = 0.005,
                 signal_scale: float = 0.025):
        self.min_history = min_history
        self.min_abs_roe = min_abs_roe
        self.signal_scale = signal_scale

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        roe = _get(row, "roe")
        if not roe or abs(roe) < self.min_abs_roe:
            return None
        if len(history) < self.min_history:
            return None

        prior = _find_prior_qoq(row, history)
        if prior is None:
            return None
        prior_roe = _get(prior, "roe")
        if not prior_roe or abs(prior_roe) < self.min_abs_roe:
            return None

        delta = roe - prior_roe
        norm_delta = delta / max(abs(prior_roe), 0.01)
        norm_delta = max(-2.0, min(2.0, norm_delta))
        if abs(norm_delta) < 0.005:
            return None

        expected_return = norm_delta * self.signal_scale
        confidence = min(abs(norm_delta) * 1.5, 0.75)
        side = "buy" if expected_return > 0 else "sell"

        return AlphaSignal(
            symbol=row.symbol, timestamp=row.timestamp, side=side,
            expected_return=expected_return, confidence=confidence,
            model_name=self.name, reason=f"roe_qoq_{delta:+.4f}",
            score=abs(expected_return) * confidence, risk_estimate=0.02,
        )


# ---------------------------------------------------------------------------
# ValuationQuantileAlpha — PE/PB 横截面分位
# ---------------------------------------------------------------------------

class ValuationQuantileAlpha(BaseAlpha):
    """PE/PB Cross-Sectional Percentile Alpha.

    (a) 经济逻辑：估值倍数横截面均值回归——最便宜的 quintile 跑赢最贵的
        quintile。用分位数而非原始倍数控制行业差异和极端值。
    (b) 预期方向：低分位（便宜）→ buy；高分位（贵）→ sell。
    (c) 已知失效模式：价值陷阱、负利润不可比、轻资产 PB 无意义。
    """
    name = "valuation_quantile"

    def __init__(self, min_cross_section: int = 5, signal_scale: float = 0.03):
        self.min_cross_section = min_cross_section
        self.signal_scale = signal_scale

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        # history 中取同一 timestamp 的 peers（横截面）
        peers = [h for h in history if h.timestamp == row.timestamp]
        if len(peers) < self.min_cross_section:
            return None

        pe_vals = [_get(h, "pe_ttm") for h in peers if _get(h, "pe_ttm") > 0]
        pb_vals = [_get(h, "pb") for h in peers if _get(h, "pb") > 0]

        row_pe = _get(row, "pe_ttm")
        row_pb = _get(row, "pb")

        pe_rank = _percentile(pe_vals, row_pe) if (row_pe > 0 and pe_vals) else 1.0
        pb_rank = _percentile(pb_vals, row_pb) if (row_pb > 0 and pb_vals) else 1.0

        composite = pe_rank * 0.5 + pb_rank * 0.5
        raw_score = 0.5 - composite
        signal = raw_score * 2.0

        if abs(signal) < 0.01:
            return None

        expected_return = signal * self.signal_scale
        confidence = min(abs(signal) * 1.2, 0.7)
        side = "buy" if expected_return > 0 else "sell"

        return AlphaSignal(
            symbol=row.symbol, timestamp=row.timestamp, side=side,
            expected_return=expected_return, confidence=confidence,
            model_name=self.name, reason=f"val_pct_pe{pe_rank:.2f}_pb{pb_rank:.2f}",
            score=abs(expected_return) * confidence, risk_estimate=0.02,
        )


# ---------------------------------------------------------------------------
# QualityCompositeAlpha — ROE 稳定性 + 低杠杆
# ---------------------------------------------------------------------------

class QualityCompositeAlpha(BaseAlpha):
    """Quality Composite Alpha.

    (a) 经济逻辑：高且稳定的 ROE 表明可持续的护城河；低杠杆降低尾部风险。
        结合稳定性与低杠杆识别真正的质量复利股，而非杠杆放大的 ROE 幻象。
    (b) 预期方向：高质量 → buy；低质量 → sell。
    (c) 已知失效模式：历史稳定性滞后于结构性破坏、过度低杠杆=投资不足。
    """
    name = "quality_composite"

    def __init__(self, min_history: int = 4, signal_scale: float = 0.02):
        self.min_history = min_history
        self.signal_scale = signal_scale

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        roe = _get(row, "roe")
        if not roe or roe == 0.0:
            return None

        # 收集同 symbol 历史 ROE
        own_roe = [_get(h, "roe") for h in history
                   if h.symbol == row.symbol and _get(h, "roe")]
        if len(own_roe) < self.min_history:
            return None

        roe_vals = own_roe[-self.min_history:] + [roe]

        # ROE level score
        roe_score = roe / (abs(roe) + 0.10)
        roe_score = max(0.0, roe_score)

        # ROE stability: 1/(1+CV)
        mu = mean(roe_vals)
        sigma = stdev(roe_vals) if len(roe_vals) >= 2 else 1.0
        cv = sigma / max(abs(mu), 0.001)
        stability = 1.0 / (1.0 + cv)

        # Leverage quality: inverse debt-to-assets
        dta = _get(row, "debt_to_assets")
        if not dta:
            dta = 0.5
        leverage_quality = 1.0 - min(dta, 0.9)

        quality = 0.4 * roe_score + 0.4 * stability + 0.2 * leverage_quality
        signal = (quality - 0.5) * 2.0

        if abs(signal) < 0.01:
            return None

        expected_return = signal * self.signal_scale
        confidence = quality * 0.7
        side = "buy" if expected_return > 0 else "sell"

        return AlphaSignal(
            symbol=row.symbol, timestamp=row.timestamp, side=side,
            expected_return=expected_return, confidence=confidence,
            model_name=self.name,
            reason=f"q_roe{roe_score:.2f}_stab{stability:.2f}_lev{leverage_quality:.2f}",
            score=abs(expected_return) * confidence, risk_estimate=0.015,
        )


# ---------------------------------------------------------------------------
# ValueGateAlpha — 分层决策 Layer 1：价值/质量门控
# ---------------------------------------------------------------------------

class ValueGateAlpha(BaseAlpha):
    """价值门控 Alpha：估值分位 + 质量门槛 → 候选池分层。

    (a) 经济逻辑：PE 分位 < 30% 且质量过硬 → 安全边际充足，值得重仓；
         PE 分位 > 70% → 高估风险，应止盈或减仓。中间地带 → 中性持有。
    (b) 预期方向：低估+高质量 → buy（tier:gold/silver）；高估 → sell。
    (c) 已知失效模式：价值陷阱（低PE因盈利崩塌）、周期股顶部低PE、
         极端熊市中分位失真（以10年历史为锚）。

    从 row.extra 读取：
      pe_percentile, pb_percentile   → 估值水位（需上游计算）
      fcf_positive_years             → 连续 FCF 为正年数
      roe_5y_avg, roe_5y_std         → 5年滚动 ROE 统计
      dividend_consecutive_years     → 连续分红年数
    """
    name = "value_gate"

    def __init__(self, signal_scale: float = 0.02):
        self.signal_scale = signal_scale

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        from sop.config import cfg

        pe_pct = _get(row, "pe_percentile", 50.0)
        pb_pct = _get(row, "pb_percentile", 50.0)
        fcf_years = int(_get(row, "fcf_positive_years", 0))
        roe_avg = _get(row, "roe_5y_avg", 0.0)
        roe_std = _get(row, "roe_5y_std", 99.0)
        div_years = int(_get(row, "dividend_consecutive_years", 0))

        v = cfg.value

        # --- 高估 → 卖出 ---
        if pe_pct > v.pe_percentile_high * 100:
            confidence = min(0.9, (pe_pct - v.pe_percentile_high * 100) / 40)
            return AlphaSignal(
                symbol=row.symbol, timestamp=row.timestamp, side="sell",
                expected_return=-self.signal_scale,
                confidence=confidence, model_name=self.name,
                reason=f"tier:overvalued_pe_pct_{pe_pct:.0f}",
                score=confidence * self.signal_scale, risk_estimate=0.02,
            )

        # --- 质量评分 ---
        quality_score = 0.0
        quality_checks = 0

        if roe_avg >= v.roe_min_5y and roe_std <= v.roe_std_max_5y:
            quality_score += 0.4
            quality_checks += 1
        if fcf_years >= v.fcf_positive_years:
            quality_score += 0.35
            quality_checks += 1
        if div_years >= v.dividend_years:
            quality_score += 0.25
            quality_checks += 1

        # 估值评分：分位越低分越高
        val_score = max(0.0, (v.pe_percentile_high * 100 - pe_pct) / (v.pe_percentile_high * 100))

        # --- 确定 tier ---
        if quality_checks >= 3 and pe_pct <= v.pe_percentile_low * 100:
            tier = "gold"
            confidence = 0.9
        elif quality_checks >= 2 and pe_pct <= v.pe_percentile_high * 100:
            tier = "silver"
            confidence = 0.6
        elif pe_pct <= v.pe_percentile_low * 100:
            tier = "silver"  # 低估但质量一般
            confidence = 0.5
        else:
            return None  # 中性区间，不产生信号

        expected_return = (quality_score * 0.6 + val_score * 0.4) * self.signal_scale * 2
        score = expected_return * confidence

        return AlphaSignal(
            symbol=row.symbol, timestamp=row.timestamp, side="buy",
            expected_return=expected_return, confidence=confidence,
            model_name=self.name,
            reason=f"tier:{tier}_q{quality_score:.2f}_v{val_score:.2f}",
            score=score, risk_estimate=0.015,
        )
