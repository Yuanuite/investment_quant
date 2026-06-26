"""Bias detection utilities — pure functions, each returns dict with is_clean, severity, details."""
from __future__ import annotations
import numpy as np
import pandas as pd


def detect_lookahead(
    factor_df: pd.DataFrame,
    return_df: pd.DataFrame,
    lag: int = 0,
    corr_threshold: float = 0.05,
) -> dict:
    """Check if factor_t correlates with return_{t+lag}.

    For lag=0, significant contemporaneous correlation flags lookahead bias:
    the factor should NOT contain information about same-period returns.
    Uses cross-sectional Spearman rank correlation, averaged over time.

    Parameters
    ----------
    factor_df : DataFrame (T x N) — factor values, index=time, columns=assets
    return_df : DataFrame (T x N) — period returns, same shape
    lag : int — offset applied to returns (0 = contemporaneous check)
    corr_threshold : float — |mean_correlation| above this triggers flag

    Returns
    -------
    dict with keys: is_clean, severity ("clean"|"warning"|"critical"), details
    """
    f, r = factor_df.align(return_df, join="inner")
    if lag != 0:
        r = r.shift(-lag)
    valid = f.notna().any(axis=1) & r.notna().any(axis=1)
    f, r = f.loc[valid], r.loc[valid]
    if len(f) < 2:
        return {"is_clean": True, "severity": "clean",
                "details": {"n_periods": len(f), "error": "insufficient_data"}}

    cors = []
    for t in f.index:
        mask = f.loc[t].notna() & r.loc[t].notna()
        if mask.sum() >= 10:
            cors.append(f.loc[t][mask].corr(r.loc[t][mask], method="spearman"))
    if not cors:
        return {"is_clean": True, "severity": "clean",
                "details": {"n_periods": len(f), "error": "no_cross_sections_with_min_10_assets"}}

    mean_cor = float(np.mean(cors))
    mean_abs = float(np.mean(np.abs(cors)))
    tstat = float(mean_cor / (np.std(cors, ddof=1) / np.sqrt(len(cors)))) if len(cors) > 1 else 0.0

    is_clean = abs(mean_cor) <= corr_threshold
    severity = "critical" if abs(mean_cor) > corr_threshold * 3 else ("warning" if not is_clean else "clean")

    return {"is_clean": is_clean, "severity": severity, "details": {
        "mean_correlation": round(mean_cor, 6),
        "mean_abs_correlation": round(mean_abs, 6),
        "t_statistic": round(tstat, 4),
        "n_cross_sections": len(cors),
        "n_periods": len(f),
        "threshold": corr_threshold,
        "lag": lag,
    }}


def detect_survivorship(
    universe_now: set | pd.Index | np.ndarray | list,
    universe_t_plus_k: set | pd.Index | np.ndarray | list,
    survival_threshold: float = 0.90,
) -> dict:
    """Check if current constituents are survivors-only.

    Compares universe_now against universe_t_plus_k (a future snapshot).
    High survival rate (most of now still present at t+k) indicates the
    current universe is dominated by survivors — using it to represent
    earlier periods introduces survivorship bias.

    Parameters
    ----------
    universe_now : iterable of asset identifiers — current constituents
    universe_t_plus_k : iterable — constituents at a future date t+k
    survival_threshold : float — survival_rate above this triggers flag

    Returns
    -------
    dict with keys: is_clean, severity ("clean"|"warning"|"critical"), details
    """
    now, future = set(universe_now), set(universe_t_plus_k)
    if not now:
        return {"is_clean": True, "severity": "clean",
                "details": {"error": "empty_universe_now"}}

    survived = now & future
    died = now - future
    born = future - now
    survival_rate = len(survived) / len(now)

    is_clean = survival_rate < survival_threshold
    severity = ("warning" if survival_rate < survival_threshold + 0.05
                else "critical") if not is_clean else "clean"

    return {"is_clean": is_clean, "severity": severity, "details": {
        "n_now": len(now), "n_future": len(future),
        "n_survived": len(survived), "n_died": len(died), "n_born": len(born),
        "survival_rate": round(survival_rate, 4),
        "attrition_rate": round(len(died) / len(now), 4),
        "birth_rate": round(len(born) / len(future), 4) if future else 0.0,
        "threshold": survival_threshold,
    }}


def check_adjustment_quality(
    prices_source_a: pd.DataFrame | pd.Series,
    prices_source_b: pd.DataFrame | pd.Series,
    threshold: float = 0.01,
) -> dict:
    """Cross-validate adjusted prices from two independent sources.

    Computes |a - b| / |a| for every observation and flags cells where
    divergence exceeds threshold. Useful for detecting bad adjustments,
    split/dividend handling errors, or stale prices.

    Parameters
    ----------
    prices_source_a : DataFrame or Series — reference adjusted prices
    prices_source_b : DataFrame or Series — comparison adjusted prices
    threshold : float — max acceptable divergence as fraction of a

    Returns
    -------
    dict with keys: is_clean, severity ("clean"|"warning"|"critical"), details
    """
    a, b = prices_source_a.align(prices_source_b, join="inner")
    if a.empty:
        return {"is_clean": True, "severity": "clean",
                "details": {"error": "no_overlapping_data"}}

    # Replace zeros with NaN to avoid inf divergence, then fill inf with large sentinel
    div = (a - b).abs() / a.abs().replace(0, np.nan)
    div = div.fillna(0.0).replace([np.inf, -np.inf], 1.0)

    bad = div > threshold
    n_total = int(div.size)
    n_bad = int(bad.sum().sum()) if isinstance(bad, pd.DataFrame) else int(bad.sum())
    bad_ratio = n_bad / n_total if n_total else 0.0

    is_clean = bad_ratio < 0.01
    severity = ("warning" if bad_ratio < 0.05 else "critical") if not is_clean else "clean"

    result = {"is_clean": is_clean, "severity": severity, "details": {
        "n_total_obs": n_total,
        "n_bad_obs": n_bad,
        "bad_ratio": round(bad_ratio, 6),
        "max_divergence": round(float(div.max().max()), 6) if isinstance(div, pd.DataFrame)
                         else round(float(div.max()), 6),
        "mean_divergence": round(float(div.mean().mean()), 6) if isinstance(div, pd.DataFrame)
                           else round(float(div.mean()), 6),
        "threshold": threshold,
    }}

    # Attach worst offenders when count is manageable
    if 0 < n_bad <= 20:
        if isinstance(div, pd.DataFrame):
            rows, cols = np.where(bad.values)
            result["details"]["worst_offenders"] = sorted(
                ({"date": str(div.index[r]), "asset": str(div.columns[c]),
                  "divergence": round(float(div.iloc[r, c]), 6)}
                 for r, c in zip(rows, cols)),
                key=lambda x: x["divergence"], reverse=True,
            )
        else:
            worst_idx = div.index[bad]
            result["details"]["worst_offenders"] = [
                {"index": str(i), "divergence": round(float(div[i]), 6)}
                for i in worst_idx
            ]

    return result
