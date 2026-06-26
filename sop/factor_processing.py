"""因子处理工具 —— 纯函数，无状态，可直接组合使用。"""
from __future__ import annotations
import statistics


def winsorize(values: list[float], clip: float = 0.01) -> list[float]:
    """MAD 法截尾：用中位数 ± 5*MAD 截断极端值，比分位数法更稳健。"""
    if len(values) < 10:
        return list(values)
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values) or 1e-10
    lo, hi = med - 5 * mad / 0.6745, med + 5 * mad / 0.6745
    return [max(lo, min(hi, v)) for v in values]


def standardize(values: list[float]) -> list[float]:
    """横截面 Z-score 标准化。空/常量序列返回全零。"""
    if len(values) < 2:
        return [0.0] * len(values)
    mu = statistics.mean(values)
    sd = statistics.stdev(values)
    return [(v - mu) / sd for v in values] if sd > 1e-12 else [0.0] * len(values)


def neutralize(factor_values: list[float], industry_labels: list[str]) -> list[float]:
    """行业中性化：取因子值对行业哑变量的残差。

    market_cap 可选作为第二回归元做市值中性化，传 market_cap 为 None 则跳过。
    """
    if len(factor_values) < 3 or len(set(industry_labels)) < 2:
        return list(factor_values)

    # 构建行业哑变量矩阵
    industries = sorted(set(industry_labels))
    idx_map = {ind: i for i, ind in enumerate(industries)}

    # OLS: y = X·β + ε, residual = y - X·β
    # 用组均值去行业效应: residual_i = factor_i - mean(factor in same industry)
    group_sums: dict[str, list[float]] = {ind: [] for ind in industries}
    for v, lab in zip(factor_values, industry_labels):
        group_sums[lab].append(v)
    group_means = {ind: statistics.mean(vs) for ind, vs in group_sums.items() if vs}

    grand_mean = statistics.mean(factor_values) if factor_values else 0.0
    return [v - (group_means.get(lab, grand_mean) - grand_mean) for v, lab in zip(factor_values, industry_labels)]


def market_cap_neutralize(factor_values: list[float], market_caps: list[float]) -> list[float]:
    """市值中性化：用简单 OLS 回归残差（factor ~ market_cap）。"""
    if len(factor_values) < 5:
        return list(factor_values)
    n = len(factor_values)
    x_mean = statistics.mean(market_caps)
    y_mean = statistics.mean(factor_values)
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(market_caps, factor_values))
    den = sum((x - x_mean) ** 2 for x in market_caps)
    beta = num / den if abs(den) > 1e-12 else 0.0
    alpha = y_mean - beta * x_mean
    return [y - (alpha + beta * x) for y, x in zip(factor_values, market_caps)]
