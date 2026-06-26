"""Factor processing tests for sop.factor_processing.

Deterministic known-input/output tests for winsorize, standardize, neutralize,
and market_cap_neutralize.  Uses unittest (standard library, zero dependencies).
"""
from __future__ import annotations

import math
import random
import unittest

from sop.factor_processing import (
    market_cap_neutralize,
    neutralize,
    standardize,
    winsorize,
)


# ---------------------------------------------------------------------------
# winsorize
# ---------------------------------------------------------------------------
class TestWinsorize(unittest.TestCase):
    """MAD-based winsorization: extreme values are capped to med +/- 5*MAD/0.6745.
    Series with fewer than 10 observations are returned unchanged."""

    # -- exact known-output tests -------------------------------------------

    def test_exact_capped_high_outlier(self):
        """Value 100 in a 10-element series is capped at ~12.516."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5, 4.5, 100.0]
        expected = [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5, 4.5, 12.516123054114159]
        result = winsorize(values)
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    def test_exact_capped_high_and_low_outliers(self):
        """Both high and low outliers are capped."""
        values = [-500.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5, 1000.0]
        result = winsorize(values)
        self.assertEqual(len(result), len(values))
        # low outlier should be raised above -500
        self.assertGreater(result[0], -500.0)
        # high outlier should be pulled below 1000
        self.assertLess(result[-1], 1000.0)

    def test_exact_no_outliers_unchanged(self):
        """When all values fall within the MAD band the output equals input."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        result = winsorize(values)
        self.assertEqual(result, values)

    # -- edge-case / boundary tests -----------------------------------------

    def test_short_series_unchanged(self):
        """Fewer than 10 observations: identity pass-through."""
        for n in range(0, 10):
            values = list(range(n))
            self.assertEqual(winsorize(values), values, msg=f"n={n}")

    def test_short_series_with_outlier_unchanged(self):
        """Even with an extreme outlier, < 10 values means no processing."""
        values = [1.0, 2.0, 100.0]
        self.assertEqual(winsorize(values), values)

    def test_all_identical_values_unchanged(self):
        """All-equal series: MAD == 0 replaced by 1e-10, so bands are huge."""
        values = [7.0] * 20
        result = winsorize(values)
        self.assertEqual(result, values)

    def test_symmetric_unchanged(self):
        """Symmetric data with no outliers remains intact."""
        values = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -2.5, 2.5, -1.5]
        result = winsorize(values)
        self.assertEqual(result, values)

    def test_clip_parameter_is_accepted_but_ignored(self):
        """The signature exposes a clip parameter but the current
        implementation uses a hard-coded 5-MAD threshold.  The call succeeds
        and returns the same result regardless of clip."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5, 4.5, 100.0]
        r_default = winsorize(values)
        r_clip = winsorize(values, clip=0.05)
        self.assertEqual(r_default, r_clip)

    # -- property-based tests -----------------------------------------------

    def test_output_length_matches_input(self):
        for _ in range(10):
            n = random.randint(1, 100)
            values = [random.uniform(-100, 100) for _ in range(n)]
            self.assertEqual(len(winsorize(values)), n)

    def test_no_nan_inf_in_output(self):
        values = [random.gauss(0, 10) for _ in range(50)]
        values.append(1e9)  # outlier
        result = winsorize(values)
        for v in result:
            self.assertTrue(math.isfinite(v), msg=f"non-finite value: {v}")


# ---------------------------------------------------------------------------
# standardize
# ---------------------------------------------------------------------------
class TestStandardize(unittest.TestCase):
    """Cross-sectional z-score standardisation: output has mean 0 and sample
    standard deviation 1 (or all zeros for constant / single-element inputs)."""

    # -- exact known-output tests -------------------------------------------

    def test_exact_three_elements(self):
        """standardize([1,2,3]) -> [-1, 0, 1]."""
        result = standardize([1.0, 2.0, 3.0])
        expected = [-1.0, 0.0, 1.0]
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    def test_exact_five_elements(self):
        """standardize([1,2,3,4,5])."""
        result = standardize([1.0, 2.0, 3.0, 4.0, 5.0])
        expected = [
            -1.2649110640673518,
            -0.6324555320336759,
            0.0,
            0.6324555320336759,
            1.2649110640673518,
        ]
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    def test_exact_two_elements(self):
        """Two values: z = (v - mu) / sd."""
        result = standardize([1.0, 5.0])
        expected = [-0.7071067811865475, 0.7071067811865475]
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    def test_exact_negative_values(self):
        """Symmetric negative/positive still centers at zero."""
        result = standardize([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
        expected = [
            -1.3363062095621219,
            -0.8017837257372732,
            -0.2672612419124244,
            0.2672612419124244,
            0.8017837257372732,
            1.3363062095621219,
        ]
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    # -- edge-case / boundary tests -----------------------------------------

    def test_single_element_returns_zero(self):
        self.assertEqual(standardize([42.0]), [0.0])
        self.assertEqual(standardize([-7.0]), [0.0])

    def test_constant_sequence_returns_zeros(self):
        for v in [0.0, 5.0, -3.0]:
            result = standardize([v] * 20)
            self.assertEqual(result, [0.0] * 20, msg=f"constant value {v}")

    def test_empty_sequence_returns_empty(self):
        self.assertEqual(standardize([]), [])

    # -- property-based tests -----------------------------------------------

    def test_mean_zero_and_std_one(self):
        """For any non-constant sequence of length >= 2, output mean == 0
        and sample std == 1."""
        rng = random.Random(42)
        for _ in range(20):
            n = rng.randint(2, 100)
            values = [rng.uniform(-50, 50) for _ in range(n)]
            # ensure non-constant
            if len(set(values)) < 2:
                continue
            result = standardize(values)
            mu = statistics_mean(result)
            sd = statistics_sample_stdev(result)
            self.assertAlmostEqual(mu, 0.0, places=12, msg=f"mean {mu}")
            self.assertAlmostEqual(sd, 1.0, places=12, msg=f"std {sd}")

    def test_output_length_matches_input(self):
        for n in (0, 1, 2, 5, 100):
            self.assertEqual(len(standardize([1.0] * n if n else [])), n)

    def test_rank_order_preserved(self):
        """Standardization is an affine transform; rank order is unchanged."""
        rng = random.Random(7)
        for _ in range(10):
            values = [rng.uniform(-100, 100) for _ in range(30)]
            result = standardize(values)
            ranks_in = _rank(values)
            ranks_out = _rank(result)
            self.assertEqual(ranks_in, ranks_out)


# ---------------------------------------------------------------------------
# neutralize (industry)
# ---------------------------------------------------------------------------
class TestNeutralizeByIndustry(unittest.TestCase):
    """Industry neutralisation: residual = factor_value - (group_mean - grand_mean).
    After neutralisation every industry group has the same mean (the grand mean)."""

    # -- exact known-output tests -------------------------------------------

    def test_exact_two_groups(self):
        """Groups A=[1,2,3] B=[10,11,12] -> residuals all at grand-mean centres."""
        values = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
        groups = ["A", "A", "A", "B", "B", "B"]
        result = neutralize(values, groups)
        expected = [5.5, 6.5, 7.5, 5.5, 6.5, 7.5]
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    def test_exact_three_groups(self):
        """Three industry groups, each with distinct mean."""
        values = [1.0, 2.0, 10.0, 11.0, 100.0, 101.0]
        groups = ["A", "A", "B", "B", "C", "C"]
        result = neutralize(values, groups)
        # after neutralisation all group means should be equal
        for grp in ["A", "B", "C"]:
            grp_vals = [result[i] for i, g in enumerate(groups) if g == grp]
            grp_mean = statistics_mean(grp_vals)
            for other in ["A", "B", "C"]:
                if other == grp:
                    continue
                other_vals = [result[i] for i, g in enumerate(groups) if g == other]
                other_mean = statistics_mean(other_vals)
                self.assertAlmostEqual(grp_mean, other_mean, places=10,
                                       msg=f"{grp} vs {other}")

    # -- edge-case / boundary tests -----------------------------------------

    def test_single_group_unchanged(self):
        """One industry only: nothing to neutralise against."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        groups = ["A", "A", "A", "A", "A"]
        self.assertEqual(neutralize(values, groups), values)

    def test_fewer_than_three_values_unchanged(self):
        self.assertEqual(neutralize([1.0, 2.0], ["A", "B"]), [1.0, 2.0])
        self.assertEqual(neutralize([1.0], ["A"]), [1.0])

    def test_single_element_per_group(self):
        """Even with 2+ groups, < 3 total values passes through."""
        result = neutralize([10.0, 20.0], ["A", "B"])
        self.assertEqual(result, [10.0, 20.0])

    def test_empty_input(self):
        self.assertEqual(neutralize([], []), [])

    # -- property-based tests -----------------------------------------------

    def test_all_groups_have_equal_mean_after_neutralize(self):
        """Key invariant: the residual centres every group at the grand mean."""
        rng = random.Random(99)
        for _ in range(10):
            n_groups = rng.randint(2, 5)
            group_names = [chr(65 + i) for i in range(n_groups)]  # A, B, C, ...
            values = []
            groups = []
            for g in group_names:
                size = rng.randint(3, 20)
                base = rng.uniform(-5, 5)
                for _ in range(size):
                    values.append(base + rng.gauss(0, 1))
                    groups.append(g)
            result = neutralize(values, groups)
            means = {}
            for v, g in zip(result, groups):
                means.setdefault(g, []).append(v)
            group_means = [statistics_mean(ms) for ms in means.values()]
            for i in range(1, len(group_means)):
                self.assertAlmostEqual(group_means[0], group_means[i], places=10)

    def test_output_length_matches_input(self):
        values = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
        groups = ["A", "A", "A", "B", "B", "B"]
        self.assertEqual(len(neutralize(values, groups)), len(values))


# ---------------------------------------------------------------------------
# market_cap_neutralize
# ---------------------------------------------------------------------------
class TestMarketCapNeutralize(unittest.TestCase):
    """Market-cap neutralisation via simple OLS: residual = y - (alpha + beta * x).
    The residuals have zero covariance with the market-cap regressor."""

    # -- exact known-output tests -------------------------------------------

    def test_exact_five_elements(self):
        """factor = 12..18, market_cap = 1..5.  Known OLS residuals."""
        factors = [12.0, 13.0, 15.0, 17.0, 18.0]
        mktcaps = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = market_cap_neutralize(factors, mktcaps)
        expected = [0.2, -0.4, 0.0, 0.4, -0.2]
        for i, (r, e) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(r, e, places=12, msg=f"index {i}")

    def test_exact_perfect_linear_relationship(self):
        """When factor == market_cap the residuals are all zero."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        mktcaps = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = market_cap_neutralize(values, mktcaps)
        for i, r in enumerate(result):
            self.assertAlmostEqual(r, 0.0, places=12, msg=f"index {i}")

    def test_exact_no_linear_relationship(self):
        """When factor is constant and uncorrelated with mktcap, residuals
        are all zero (beta=0, alpha=mean)."""
        values = [1.0, 1.0, 1.0, 1.0, 1.0]
        mktcaps = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = market_cap_neutralize(values, mktcaps)
        for r in result:
            self.assertAlmostEqual(r, 0.0, places=12)

    # -- edge-case / boundary tests -----------------------------------------

    def test_fewer_than_five_values_unchanged(self):
        result = market_cap_neutralize([1.0, 2.0, 3.0], [1e9, 2e9, 3e9])
        self.assertEqual(result, [1.0, 2.0, 3.0])
        result2 = market_cap_neutralize([1.0, 2.0, 3.0, 4.0], [1e9, 2e9, 3e9, 4e9])
        self.assertEqual(result2, [1.0, 2.0, 3.0, 4.0])

    def test_constant_market_cap(self):
        """When all market caps are equal den ~ 0, beta = 0 by guard."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        mktcaps = [10.0] * 5
        result = market_cap_neutralize(values, mktcaps)
        # beta = 0, alpha = mean(y), residuals = y - mean(y)
        expected = standardize(values)
        # Actually standardize divides by stdev — this gives raw demean
        # beta=0, alpha=mean: residual_i = y_i - mean(y)
        mu = statistics_mean(values)
        for i, r in enumerate(result):
            self.assertAlmostEqual(r, values[i] - mu, places=12, msg=f"index {i}")

    def test_empty_input(self):
        self.assertEqual(market_cap_neutralize([], []), [])

    # -- property-based tests -----------------------------------------------

    def test_residuals_zero_covariance_with_regressor(self):
        """After neutralisation, cov(result, market_cap) == 0 (OLS property)."""
        rng = random.Random(42)
        for _ in range(10):
            n = rng.randint(10, 60)
            mktcaps = [rng.uniform(1e9, 1e11) for _ in range(n)]
            factors = [0.3 * math.log(mc) + rng.gauss(0, 0.2) for mc in mktcaps]
            result = market_cap_neutralize(factors, mktcaps)
            cov = _covariance(result, mktcaps)
            # Market caps are 1e9–1e11; floating-point cancellation limits
            # precision.  Use absolute delta (many orders below raw covariance).
            self.assertLess(abs(cov), 1e-3, msg=f"covariance {cov}")

    def test_output_length_matches_input(self):
        factors = [12.0, 13.0, 15.0, 17.0, 18.0]
        mktcaps = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(len(market_cap_neutralize(factors, mktcaps)), len(factors))

    def test_residuals_mean_zero(self):
        """OLS residuals always sum to (near) zero."""
        rng = random.Random(17)
        for _ in range(10):
            n = rng.randint(10, 50)
            mktcaps = [rng.uniform(1e9, 1e11) for _ in range(n)]
            factors = [rng.gauss(0, 1) for _ in range(n)]
            result = market_cap_neutralize(factors, mktcaps)
            self.assertAlmostEqual(statistics_mean(result), 0.0, places=10)


# ===================================================================
# helpers (standard-library only, no external dependencies)
# ===================================================================
def statistics_mean(vals):
    """Arithmetic mean — avoids importing statistics in the helpers."""
    n = len(vals)
    return sum(vals) / n if n else 0.0


def statistics_sample_stdev(vals):
    """Sample standard deviation (n-1 denominator)."""
    n = len(vals)
    if n < 2:
        return 0.0
    mu = statistics_mean(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def _rank(seq):
    """Return rank (1-based) for each element.  Ties get the minimum rank."""
    indexed = sorted(enumerate(seq), key=lambda x: x[1])
    ranks = [0] * len(seq)
    for rank_pos, (orig_idx, _) in enumerate(indexed, start=1):
        ranks[orig_idx] = rank_pos
    return ranks


def _covariance(x, y):
    """Sample covariance between x and y."""
    n = len(x)
    mx = statistics_mean(x)
    my = statistics_mean(y)
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (n - 1) if n > 1 else 0.0


if __name__ == "__main__":
    unittest.main()
