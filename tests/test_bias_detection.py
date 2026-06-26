"""Bias detection tests for sop.bias_detection."""
import unittest

import numpy as np
import pandas as pd

from sop.bias_detection import (
    detect_lookahead,
    detect_survivorship,
    check_adjustment_quality,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clean_ts(n_assets=20, n_periods=100):
    """Factor and returns drawn independently — no lookahead bias."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n_periods, freq="B")
    assets = [f"A{i:03d}" for i in range(n_assets)]
    factor = pd.DataFrame(rng.normal(0, 1, (n_periods, n_assets)),
                          index=dates, columns=assets)
    returns = pd.DataFrame(rng.normal(0, 0.02, (n_periods, n_assets)),
                           index=dates, columns=assets)
    return factor, returns


def _make_biased_ts(n_assets=20, n_periods=100):
    """Factor_t is constructed FROM return_t — strong contemporaneous
    correlation flags lookahead bias."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n_periods, freq="B")
    assets = [f"A{i:03d}" for i in range(n_assets)]
    noise = rng.normal(0, 0.02, (n_periods, n_assets))
    future_returns = rng.normal(0, 0.02, (n_periods, n_assets))
    # Factor bleeds future return information
    factor = future_returns * 0.5 + rng.normal(0, 0.01, (n_periods, n_assets))
    returns = future_returns + noise * 0.2
    factor_df = pd.DataFrame(factor, index=dates, columns=assets)
    return_df = pd.DataFrame(returns, index=dates, columns=assets)
    return factor_df, return_df


# ---------------------------------------------------------------------------
# detect_lookahead
# ---------------------------------------------------------------------------

class TestDetectLookahead(unittest.TestCase):

    # -- Happy path ---------------------------------------------------------

    def test_clean_data_is_clean(self):
        factor_df, return_df = _make_clean_ts()
        result = detect_lookahead(factor_df, return_df, lag=0)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["severity"], "clean")

    def test_biased_data_not_clean(self):
        factor_df, return_df = _make_biased_ts()
        result = detect_lookahead(factor_df, return_df, lag=0)
        self.assertFalse(result["is_clean"])
        self.assertIn(result["severity"], ("warning", "critical"))

    def test_biased_data_severity_critical_when_correlation_is_high(self):
        """With the biased generator the mean correlation is far above
        threshold, so severity should be critical."""
        factor_df, return_df = _make_biased_ts(n_assets=50, n_periods=200)
        result = detect_lookahead(factor_df, return_df, lag=0, corr_threshold=0.05)
        self.assertEqual(result["severity"], "critical")
        self.assertGreater(abs(result["details"]["mean_correlation"]), 0.05)

    def test_severity_warning_when_correlation_moderate(self):
        """Set a threshold so the biased correlation falls in the
        warning band (between threshold and 3x threshold)."""
        factor_df, return_df = _make_biased_ts(n_assets=50, n_periods=200)
        # The biased generator produces mean_cor ~0.66; with threshold=0.25
        # the warning band is (0.25, 0.75) and 0.66 falls in it.
        result = detect_lookahead(factor_df, return_df, lag=0, corr_threshold=0.25)
        self.assertEqual(result["severity"], "warning")
        self.assertFalse(result["is_clean"])

    # -- Output schema ------------------------------------------------------

    def test_result_has_expected_keys(self):
        factor_df, return_df = _make_clean_ts()
        result = detect_lookahead(factor_df, return_df, lag=0)
        for key in ("is_clean", "severity", "details"):
            self.assertIn(key, result)
        details = result["details"]
        for key in ("mean_correlation", "mean_abs_correlation", "t_statistic",
                     "n_cross_sections", "n_periods", "threshold", "lag"):
            self.assertIn(key, details)

    # -- Lag parameter ------------------------------------------------------

    def test_lag_parameter_passed_through(self):
        factor_df, return_df = _make_clean_ts()
        result = detect_lookahead(factor_df, return_df, lag=3)
        self.assertEqual(result["details"]["lag"], 3)

    # -- Edge cases ---------------------------------------------------------

    def test_insufficient_periods_returns_clean(self):
        """Only one row — can't compute correlation, returns clean."""
        factor_df = pd.DataFrame({"A": [0.01]}, index=[pd.Timestamp("2020-01-02")])
        return_df = pd.DataFrame({"A": [0.02]}, index=[pd.Timestamp("2020-01-02")])
        result = detect_lookahead(factor_df, return_df, lag=0)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["details"]["error"], "insufficient_data")

    def test_no_cross_section_with_min_10_assets(self):
        """Every cross-section has fewer than 10 valid asset pairs."""
        dates = pd.date_range("2020-01-01", periods=20, freq="B")
        assets = [f"A{i:03d}" for i in range(5)]  # only 5 assets
        rng = np.random.default_rng(42)
        factor_df = pd.DataFrame(rng.normal(0, 1, (20, 5)),
                                 index=dates, columns=assets)
        return_df = pd.DataFrame(rng.normal(0, 0.02, (20, 5)),
                                 index=dates, columns=assets)
        result = detect_lookahead(factor_df, return_df, lag=0)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["details"]["error"],
                         "no_cross_sections_with_min_10_assets")

    # -- Alignment / NaN handling -------------------------------------------

    def test_misaligned_assets_are_inner_joined(self):
        """Only overlapping assets and dates are used."""
        rng = np.random.default_rng(42)
        dates_a = pd.date_range("2020-01-01", periods=30, freq="B")
        dates_b = pd.date_range("2020-01-10", periods=30, freq="B")
        factor_df = pd.DataFrame(rng.normal(0, 1, (30, 15)),
                                 index=dates_a,
                                 columns=[f"F{i:03d}" for i in range(15)])
        return_df = pd.DataFrame(rng.normal(0, 0.02, (30, 15)),
                                 index=dates_b,
                                 columns=[f"F{i:03d}" for i in range(5, 20)])
        result = detect_lookahead(factor_df, return_df, lag=0)
        self.assertIsNotNone(result["details"].get("n_periods"))
        self.assertGreater(result["details"]["n_cross_sections"], 0)

    def test_nan_rows_are_dropped(self):
        """Rows where all values are NaN for either factor or returns are
        excluded before correlation computation."""
        factor_df, return_df = _make_clean_ts(n_assets=20, n_periods=100)
        factor_df.iloc[:10, :] = np.nan  # first 10 periods all-NaN for factor
        result = detect_lookahead(factor_df, return_df, lag=0)
        self.assertEqual(result["details"]["n_periods"], 90)

    # -- Custom threshold ---------------------------------------------------

    def test_custom_corr_threshold_respected(self):
        factor_df, return_df = _make_biased_ts(n_assets=50, n_periods=200)
        # The biased generator produces mean_cor ~0.66; use threshold=0.80
        # so it comfortably exceeds the observed correlation.
        result = detect_lookahead(factor_df, return_df, lag=0, corr_threshold=0.80)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["severity"], "clean")
        self.assertEqual(result["details"]["threshold"], 0.80)


# ---------------------------------------------------------------------------
# detect_survivorship
# ---------------------------------------------------------------------------

class TestDetectSurvivorship(unittest.TestCase):

    # -- Happy path ---------------------------------------------------------

    def test_natural_attrition_is_clean(self):
        """4 of 10 survive — natural attrition, no survivorship bias."""
        now = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"}
        future = {"A", "B", "C", "D", "X", "Y", "Z"}
        result = detect_survivorship(now, future)
        self.assertAlmostEqual(result["details"]["survival_rate"], 0.4)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["severity"], "clean")

    def test_survivor_only_set_is_critical(self):
        """100% survival — the universe is survivors-only."""
        now = {"A", "B", "C", "D", "E"}
        future = {"A", "B", "C", "D", "E", "X", "Y"}
        result = detect_survivorship(now, future)
        self.assertAlmostEqual(result["details"]["survival_rate"], 1.0)
        self.assertFalse(result["is_clean"])
        self.assertEqual(result["severity"], "critical")

    # -- Severity bands -----------------------------------------------------

    def test_severity_warning_for_high_but_below_critical_survival(self):
        """With default threshold=0.90, survival_rate between 0.90 and
        0.95 yields 'warning'."""
        now = {f"A{i}" for i in range(100)}
        # 91 of 100 survive → survival = 0.91, which is < 0.95 so warning
        survived = {f"A{i}" for i in range(91)}
        future = survived | {f"B{i}" for i in range(10)}
        result = detect_survivorship(now, future)
        self.assertFalse(result["is_clean"])
        self.assertEqual(result["severity"], "warning")

    def test_severity_clean_for_survival_below_threshold(self):
        """With threshold=0.90, survival_rate=0.89 is clean."""
        now = {f"A{i}" for i in range(100)}
        survived = {f"A{i}" for i in range(89)}
        future = survived | {f"B{i}" for i in range(20)}
        result = detect_survivorship(now, future)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["severity"], "clean")

    def test_custom_threshold_changes_severity(self):
        """A survival_rate of 0.86 is critical with threshold=0.80 but
        clean with threshold=0.90.  (Avoids the 85/100 = 0.85 floating-point
        boundary where 0.80+0.05 = 0.8500…001 > 0.85.)"""
        now = {f"A{i}" for i in range(100)}
        survived = {f"A{i}" for i in range(86)}
        future = survived | {f"B{i}" for i in range(20)}
        # threshold=0.80 → 0.86 > 0.80 → not clean; 0.86 > 0.85 → critical
        result_low = detect_survivorship(now, future, survival_threshold=0.80)
        self.assertEqual(result_low["severity"], "critical")
        # threshold=0.90 → 0.86 < 0.90 → is_clean = True → clean
        result_high = detect_survivorship(now, future, survival_threshold=0.90)
        self.assertTrue(result_high["is_clean"])
        self.assertEqual(result_high["severity"], "clean")

    # -- Empty / edge cases -------------------------------------------------

    def test_empty_now_returns_clean(self):
        result = detect_survivorship(set(), {"A", "B"})
        self.assertTrue(result["is_clean"])
        self.assertIn("error", result["details"])

    def test_empty_future(self):
        """All current assets died — 0% survival, clean (below threshold)."""
        now = {"A", "B", "C"}
        result = detect_survivorship(now, set())
        self.assertAlmostEqual(result["details"]["survival_rate"], 0.0)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["details"]["n_survived"], 0)
        self.assertEqual(result["details"]["n_died"], 3)
        self.assertEqual(result["details"]["n_born"], 0)

    # -- Input types --------------------------------------------------------

    def test_accepts_list_input(self):
        result = detect_survivorship(["A", "B", "C"], ["A", "B", "D", "E"])
        self.assertAlmostEqual(result["details"]["survival_rate"], 0.6667, places=4)

    def test_accepts_numpy_array_input(self):
        result = detect_survivorship(
            np.array(["A", "B", "C", "D"]),
            np.array(["A", "B", "E", "F"]),
        )
        self.assertAlmostEqual(result["details"]["survival_rate"], 0.5)

    def test_accepts_pandas_index_input(self):
        result = detect_survivorship(
            pd.Index(["A", "B", "C", "D", "E"]),
            pd.Index(["A", "B", "C"]),
        )
        self.assertAlmostEqual(result["details"]["survival_rate"], 0.6)
        # 3 of 5 survive → 0.6 < 0.90 → clean
        self.assertTrue(result["is_clean"])

    # -- Output schema ------------------------------------------------------

    def test_details_contain_expected_keys(self):
        result = detect_survivorship({"A", "B", "C"}, {"A", "B", "D"})
        details = result["details"]
        for key in ("n_now", "n_future", "n_survived", "n_died", "n_born",
                     "survival_rate", "attrition_rate", "birth_rate",
                     "threshold"):
            self.assertIn(key, details)

    def test_counts_are_consistent(self):
        now = {"A", "B", "C", "D", "E", "F"}
        future = {"A", "B", "G", "H"}
        result = detect_survivorship(now, future)
        d = result["details"]
        self.assertEqual(d["n_now"], 6)
        self.assertEqual(d["n_future"], 4)
        self.assertEqual(d["n_survived"], 2)  # A, B
        self.assertEqual(d["n_died"], 4)       # C, D, E, F
        self.assertEqual(d["n_born"], 2)        # G, H
        self.assertEqual(d["n_survived"] + d["n_died"], d["n_now"])
        self.assertEqual(d["n_survived"] + d["n_born"], d["n_future"])


# ---------------------------------------------------------------------------
# check_adjustment_quality
# ---------------------------------------------------------------------------

class TestCheckAdjustmentQuality(unittest.TestCase):

    def test_identical_prices_are_clean(self):
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        assets = ["A", "B", "C"]
        a = pd.DataFrame(np.ones((50, 3)) * 100, index=dates, columns=assets)
        b = pd.DataFrame(np.ones((50, 3)) * 100, index=dates, columns=assets)
        result = check_adjustment_quality(a, b)
        self.assertTrue(result["is_clean"])
        self.assertEqual(result["severity"], "clean")
        self.assertEqual(result["details"]["n_bad_obs"], 0)
        self.assertAlmostEqual(result["details"]["bad_ratio"], 0.0)

    def test_divergent_prices_detected(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="B")
        assets = ["A", "B"]
        a = pd.DataFrame(100.0, index=dates, columns=assets)
        b = pd.DataFrame(100.0, index=dates, columns=assets)
        b.iloc[0, 0] = 90.0  # 10% divergence
        b.iloc[1, 1] = 85.0  # 15% divergence
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertFalse(result["is_clean"])
        self.assertEqual(result["details"]["n_bad_obs"], 2)
        self.assertGreater(result["details"]["bad_ratio"], 0.0)

    def test_no_overlap_returns_clean(self):
        a = pd.Series([100], index=[pd.Timestamp("2020-01-01")])
        b = pd.Series([100], index=[pd.Timestamp("2021-01-01")])
        result = check_adjustment_quality(a, b)
        self.assertTrue(result["is_clean"])
        self.assertIn("error", result["details"])

    def test_series_input(self):
        a = pd.Series([100, 100, 100], index=pd.date_range("2020-01-01", periods=3))
        b = pd.Series([100, 95, 100], index=pd.date_range("2020-01-01", periods=3))
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertFalse(result["is_clean"])
        self.assertEqual(result["details"]["n_bad_obs"], 1)

    def test_zero_prices_replaced_to_avoid_inf(self):
        """Zero prices in source_a are replaced with NaN before division
        to avoid inf divergence values."""
        dates = pd.date_range("2020-01-01", periods=3, freq="B")
        a = pd.DataFrame({"X": [0.0, 100.0, 100.0]}, index=dates)
        b = pd.DataFrame({"X": [0.0, 100.0, 90.0]}, index=dates)
        # Row 0: 0 vs 0 → a.abs()=0 replaced with NaN → div=NaN → fillna(0) → 0
        # Row 1: |100-100|/100 = 0
        # Row 2: |100-90|/100 = 0.10 → bad
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertFalse(result["is_clean"])
        self.assertEqual(result["details"]["n_bad_obs"], 1)

    def test_severity_warning_moderate_bad_ratio(self):
        """bad_ratio between 0.01 and 0.05 yields warning."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        assets = [f"A{i:03d}" for i in range(10)]
        a = pd.DataFrame(rng.uniform(50, 150, (100, 10)),
                         index=dates, columns=assets)
        b = a.copy()
        # Corrupt ~2% of cells
        b.values.flat[::50] *= 1.05
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertEqual(result["severity"], "warning")

    def test_severity_critical_high_bad_ratio(self):
        """bad_ratio >= 0.05 yields critical."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=10, freq="B")
        assets = [f"A{i:03d}" for i in range(5)]
        a = pd.DataFrame(rng.uniform(50, 150, (10, 5)),
                         index=dates, columns=assets)
        b = a.copy()
        # Corrupt ~20% of cells
        b.values.flat[::5] *= 1.30
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertEqual(result["severity"], "critical")

    def test_worst_offenders_when_small_bad_count(self):
        dates = pd.date_range("2020-01-01", periods=5, freq="B")
        a = pd.DataFrame({"X": [100, 100, 100, 100, 100]}, index=dates)
        b = pd.DataFrame({"X": [100, 95, 90, 100, 100]}, index=dates)
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertIn("worst_offenders", result["details"])
        self.assertEqual(len(result["details"]["worst_offenders"]), 2)

    def test_no_worst_offenders_when_bad_count_exceeds_20(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=30, freq="B")
        assets = [f"A{i:03d}" for i in range(5)]
        a = pd.DataFrame(rng.uniform(50, 150, (30, 5)),
                         index=dates, columns=assets)
        b = a.copy()
        b.values.flat[::3] *= 1.15
        result = check_adjustment_quality(a, b, threshold=0.01)
        self.assertNotIn("worst_offenders", result["details"])


if __name__ == "__main__":
    unittest.main()
