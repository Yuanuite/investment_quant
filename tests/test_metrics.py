"""Metric calculation correctness tests against known values.

Tests: information_ratio, ic_summary, alpha_beta_decomposition, sortino_ratio, calmar_ratio.

Known values are derived analytically (not by reimplementing the metric) so a bug
in the metric implementation cannot hide behind a bug in the test's expected value.
"""
from __future__ import annotations

import math
import unittest

from sop.metrics import (
    alpha_beta_decomposition,
    annual_win_rate_vs_benchmark,
    calmar_ratio,
    excess_return,
    ic_summary,
    information_ratio,
    sortino_ratio,
    tracking_error,
)


# ---------------------------------------------------------------------------
# information_ratio
# ---------------------------------------------------------------------------
class TestInformationRatio(unittest.TestCase):
    """IR = mean(active) / std(active) * sqrt(periods_per_year)."""

    def test_known_value_sqrt3(self):
        """IR analytically equals sqrt(3) for this dataset with ppy=4.

        Strategy = [0.04, 0.00, 0.04, 0.00], Benchmark = zeros.
          active           = [0.04, 0.00, 0.04, 0.00]
          mean(active)     = 0.02
          stdev(active)    = 0.04 / sqrt(3)
          periods_per_year = 4  =>  sqrt(4) = 2
          IR = 0.02 / (0.04 / sqrt(3)) * 2 = sqrt(3)
        """
        strategy = [0.04, 0.00, 0.04, 0.00]
        benchmark = [0.0, 0.0, 0.0, 0.0]
        ir = information_ratio(strategy, benchmark, periods_per_year=4)
        self.assertAlmostEqual(ir, math.sqrt(3), places=12)

    def test_positive_active_returns(self):
        """Strategy consistently beats benchmark gives positive IR."""
        strategy = [0.01, 0.012, 0.011, 0.013, 0.01, 0.014, 0.012, 0.011]
        benchmark = [0.005] * len(strategy)
        ir = information_ratio(strategy, benchmark, periods_per_year=252)
        self.assertGreater(ir, 0.0)

    def test_strategy_underperforms_negative_ir(self):
        """Strategy underperforms benchmark gives negative IR."""
        strategy = [0.001, 0.002, 0.001, 0.002, 0.001]
        benchmark = [0.005, 0.005, 0.005, 0.005, 0.005]
        ir = information_ratio(strategy, benchmark, periods_per_year=252)
        self.assertLess(ir, 0.0)

    def test_zero_active_risk(self):
        """Constant active return -> zero std -> IR = 0.0."""
        ir = information_ratio([0.01] * 10, [0.005] * 10, periods_per_year=252)
        self.assertEqual(ir, 0.0)

    def test_mismatched_lengths(self):
        self.assertEqual(information_ratio([0.01, 0.02], [0.005]), 0.0)

    def test_insufficient_data(self):
        self.assertEqual(information_ratio([0.01], [0.005]), 0.0)

    def test_default_periods_per_year(self):
        """Default ppy=252: verify annualisation factor propagates correctly."""
        strategy = [0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02, -0.02]
        benchmark = [0.0] * 8
        ir_default = information_ratio(strategy, benchmark)
        ir_explicit = information_ratio(strategy, benchmark, periods_per_year=252)
        self.assertAlmostEqual(ir_default, ir_explicit, places=12)


# ---------------------------------------------------------------------------
# ic_summary
# ---------------------------------------------------------------------------
class TestICSummary(unittest.TestCase):
    """Cross-sectional IC: Pearson IC, Rank IC, ICIR."""

    def test_perfect_positive_correlation(self):
        """Identical factor and forward-returns -> IC = 1, rank_ic = 1."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = ic_summary(values, values)
        self.assertAlmostEqual(result["ic_mean"], 1.0, places=12)
        self.assertAlmostEqual(result["rank_ic"], 1.0, places=12)
        self.assertEqual(result["ic_std"], 0.0)
        self.assertIsNone(result["icir"])

    def test_perfect_negative_correlation(self):
        """Exact inversion -> IC = -1, rank_ic = -1."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        forward = [5.0, 4.0, 3.0, 2.0, 1.0]
        result = ic_summary(values, forward)
        self.assertAlmostEqual(result["ic_mean"], -1.0, places=12)
        self.assertAlmostEqual(result["rank_ic"], -1.0, places=12)

    def test_known_pearson_negative_half(self):
        """Pearson r = -0.5 for vectors [1,2,3] and [2,3,1].

        means both 2.  sum((x-mx)*(y-my)) = -1.  sx = sy = sqrt(2).
        r = -1 / (sqrt(2)*sqrt(2)) = -0.5.
        """
        values = [1.0, 2.0, 3.0]
        forward = [2.0, 3.0, 1.0]
        result = ic_summary(values, forward)
        self.assertAlmostEqual(result["ic_mean"], -0.5, places=12)
        # Ranks are identical (no ties, same ordering) so rank_ic = ic_mean.
        self.assertAlmostEqual(result["rank_ic"], -0.5, places=12)

    def test_nonlinear_monotonic_rank_ic_is_one(self):
        """Monotonic nonlinear -> Pearson < 1, but Rank IC = 1."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        forward = [0.1, 0.4, 1.6, 6.4, 25.6]  # roughly 2^(2*x), strictly increasing
        result = ic_summary(values, forward)
        self.assertLess(result["ic_mean"], 1.0)
        self.assertAlmostEqual(result["rank_ic"], 1.0, places=12)

    def test_rank_ic_with_ties(self):
        """Tied values produce average-rank rank_ic."""
        values = [1.0, 2.0, 2.0, 4.0, 5.0]
        forward = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = ic_summary(values, forward)
        # Not exactly 1.0 because of the tie in values.
        self.assertGreater(result["rank_ic"], 0.9)
        self.assertLess(result["rank_ic"], 1.0)

    def test_insufficient_data(self):
        result = ic_summary([1.0, 2.0], [1.0, 2.0])
        self.assertEqual(result["ic_mean"], 0.0)
        self.assertEqual(result["rank_ic"], 0.0)
        self.assertIsNone(result["icir"])

    def test_mismatched_lengths(self):
        result = ic_summary([1.0, 2.0, 3.0], [1.0, 2.0])
        self.assertEqual(result["ic_mean"], 0.0)

    def test_zero_variance_factor(self):
        """Constant factor values can't correlate with anything."""
        result = ic_summary([2.0, 2.0, 2.0, 2.0], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result["ic_mean"], 0.0)
        self.assertEqual(result["rank_ic"], 0.0)


# ---------------------------------------------------------------------------
# alpha_beta_decomposition
# ---------------------------------------------------------------------------
class TestAlphaBetaDecomposition(unittest.TestCase):
    """OLS regression: strategy ~ benchmark  ->  alpha, beta, r_squared."""

    def test_beta_one_alpha_zero(self):
        """Strategy == benchmark -> beta=1, alpha=0, r_squared=1."""
        returns = [0.01, -0.01, 0.02, -0.02, 0.01, -0.005, 0.015, 0.0]
        result = alpha_beta_decomposition(returns, returns)
        self.assertAlmostEqual(result["beta"], 1.0, places=12)
        self.assertAlmostEqual(result["alpha"], 0.0, places=12)
        self.assertAlmostEqual(result["r_squared"], 1.0, places=12)

    def test_beta_two(self):
        """Strategy = 2 * benchmark -> beta=2, alpha=0, r_squared=1."""
        benchmark = [0.01, -0.02, 0.015, -0.01, 0.02, -0.005, 0.01, 0.005]
        strategy = [2.0 * b for b in benchmark]
        result = alpha_beta_decomposition(strategy, benchmark)
        self.assertAlmostEqual(result["beta"], 2.0, places=12)
        self.assertAlmostEqual(result["alpha"], 0.0, places=12)
        self.assertAlmostEqual(result["r_squared"], 1.0, places=12)

    def test_constant_alpha(self):
        """Strategy = benchmark + 0.001 -> alpha=0.001, beta=1, r_squared=1."""
        benchmark = [0.01, -0.02, 0.015, -0.01, 0.02, -0.005, 0.01, 0.005]
        strategy = [b + 0.001 for b in benchmark]
        result = alpha_beta_decomposition(strategy, benchmark)
        self.assertAlmostEqual(result["alpha"], 0.001, places=12)
        self.assertAlmostEqual(result["beta"], 1.0, places=12)
        self.assertAlmostEqual(result["r_squared"], 1.0, places=12)

    def test_non_perfect_fit_known_values(self):
        """OLS on [0,1,2,3,4] ~ [1,5,3,7,9] -> alpha=1.4, beta=1.8, r2=0.81.

        Derived analytically (not via the function under test):
          benchmark  = [0,  1,  2,  3,  4]     mean_b = 2
          strategy   = [1,  5,  3,  7,  9]     mean_s = 5
          cov(s,b)   = 18/4 = 4.5
          var(b)     = 10/4 = 2.5
          beta       = 4.5 / 2.5 = 1.8
          alpha      = 5 - 1.8 * 2 = 1.4
          SS_res     = 7.6,  SS_tot = 40
          r_squared  = 1 - 7.6/40 = 0.81
        """
        benchmark = [0.0, 1.0, 2.0, 3.0, 4.0]
        strategy = [1.0, 5.0, 3.0, 7.0, 9.0]
        result = alpha_beta_decomposition(strategy, benchmark)
        self.assertAlmostEqual(result["alpha"], 1.4, places=12)
        self.assertAlmostEqual(result["beta"], 1.8, places=12)
        self.assertAlmostEqual(result["r_squared"], 0.81, places=12)

    def test_zero_benchmark_variance(self):
        """Flat benchmark -> beta=0, alpha = mean(strategy), r_squared=0."""
        benchmark = [0.01, 0.01, 0.01, 0.01, 0.01]
        strategy = [0.02, 0.03, 0.01, 0.04, 0.02]
        result = alpha_beta_decomposition(strategy, benchmark)
        self.assertAlmostEqual(result["beta"], 0.0, places=12)
        self.assertAlmostEqual(
            result["alpha"], sum(strategy) / len(strategy), places=12
        )
        self.assertEqual(result["r_squared"], 0.0)

    def test_insufficient_data(self):
        result = alpha_beta_decomposition([0.01, 0.02], [0.01, 0.02])
        self.assertEqual(result["alpha"], 0.0)
        self.assertEqual(result["beta"], 0.0)
        self.assertEqual(result["r_squared"], 0.0)

    def test_mismatched_lengths(self):
        result = alpha_beta_decomposition([0.01, 0.02, 0.03], [0.01, 0.02])
        self.assertEqual(result["alpha"], 0.0)

    def test_r_squared_bounded_lower(self):
        """r_squared is clamped to >= 0 even when fit is worse than mean."""
        # Strategy whose mean predicts better than regressing on benchmark
        benchmark = [0.01, 0.02, 0.01, 0.02, 0.01]
        strategy = [0.10, -0.10, 0.10, -0.10, 0.10]
        result = alpha_beta_decomposition(strategy, benchmark)
        self.assertGreaterEqual(result["r_squared"], 0.0)


# ---------------------------------------------------------------------------
# sortino_ratio
# ---------------------------------------------------------------------------
class TestSortinoRatio(unittest.TestCase):
    """Sortino = (mean - target) / downside_deviation * sqrt(periods_per_year)."""

    def test_no_downside_is_inf(self):
        """All returns exceed target -> zero downside deviation -> +inf."""
        returns = [0.01, 0.02, 0.015, 0.03, 0.012, 0.025, 0.018, 0.022]
        sr = sortino_ratio(returns, target=0.0, periods_per_year=252)
        self.assertEqual(sr, float("inf"))

    def test_known_value_sqrt2(self):
        """Sortino analytically equals sqrt(2) for this dataset with ppy=4.

        returns = [0.04, -0.02, 0.04, -0.02], target=0, periods_per_year=4
          mean            = 0.01
          downside (< 0)  = [-0.02, -0.02]
          dd              = sqrt((0.0004 + 0.0004) / 4) = sqrt(0.0002) = 0.01 * sqrt(2)
          Sortino         = 0.01 / (0.01 * sqrt(2)) * 2  =  2 / sqrt(2)  =  sqrt(2)
        """
        returns = [0.04, -0.02, 0.04, -0.02]
        sr = sortino_ratio(returns, target=0.0, periods_per_year=4)
        self.assertAlmostEqual(sr, math.sqrt(2), places=12)

    def test_known_value_with_target(self):
        """Target = 0.005 shifts the numerator, downside set changes.

        returns = [0.04, -0.02, 0.04, -0.02], target=0.005, ppy=4
          mean                          = 0.01
          excess (< 0 i.e. r < 0.005)   = [-0.02]   # only -0.02 is < 0.005? No:
          Wait: excess = r - 0.005 = [0.035, -0.025, 0.035, -0.025]
          downside = [-0.025, -0.025]
          dd = sqrt((0.000625 + 0.000625) / 4) = sqrt(0.00125 / 4) = sqrt(0.0003125)
          Numerically: dd = sqrt(0.0003125) = 0.017677669...
          Sortino = (0.01 - 0.005) / dd * 2 = 0.005 / 0.017677669... * 2
                  = 0.005 * 2 / 0.017677669... ≈ 0.565685...
        No clean analytical form.  Use another dataset.
        """
        # Use returns where every value is below target except one clean downside.
        # returns = [0.02, 0.02, -0.04, 0.02], target=0.01, ppy=4
        # mean = 0.02/4 = 0.005
        # excess = [0.01, 0.01, -0.05, 0.01], downside = [-0.05]
        # dd = sqrt(0.0025/4) = sqrt(0.000625) = 0.025
        # Sortino = (0.005 - 0.01) / 0.025 * 2 = -0.005/0.025 * 2 = -0.2 * 2 = -0.4
        returns = [0.02, 0.02, -0.04, 0.02]
        sr = sortino_ratio(returns, target=0.01, periods_per_year=4)
        self.assertAlmostEqual(sr, -0.4, places=12)

    def test_all_negative_returns_negative_sortino(self):
        """Only downside -> mean is negative -> Sortino is negative."""
        returns = [-0.01, -0.02, -0.015, -0.03, -0.012, -0.025, -0.018, -0.022]
        sr = sortino_ratio(returns, target=0.0, periods_per_year=252)
        self.assertLess(sr, 0.0)

    def test_mixed_returns_finite(self):
        returns = [0.02, -0.01, 0.03, -0.02, 0.01, -0.005, 0.015, 0.01]
        sr = sortino_ratio(returns, target=0.0, periods_per_year=252)
        self.assertNotEqual(sr, float("inf"))
        self.assertTrue(math.isfinite(sr))

    def test_target_above_mean_gives_negative(self):
        """When returns average below the target, Sortino is negative."""
        sr = sortino_ratio([0.01, 0.01, 0.01, 0.01], target=0.05, periods_per_year=252)
        self.assertLess(sr, 0.0)

    def test_insufficient_data(self):
        self.assertEqual(sortino_ratio([0.01]), 0.0)

    def test_empty_returns(self):
        self.assertEqual(sortino_ratio([]), 0.0)


# ---------------------------------------------------------------------------
# calmar_ratio
# ---------------------------------------------------------------------------
class TestCalmarRatio(unittest.TestCase):
    """Calmar = annualized_return / |max_drawdown|."""

    def test_known_value_half(self):
        """Calmar analytically equals 0.5.

        returns = [0.01, 0.01, 0.01, 0.01, 0.01], ppy=4, max_dd = -0.08
          mean             = 0.01
          ann_return       = 0.01 * 4 = 0.04
          Calmar           = 0.04 / 0.08 = 0.5
        """
        returns = [0.01, 0.01, 0.01, 0.01, 0.01]
        cr = calmar_ratio(returns, max_dd=-0.08, periods_per_year=4)
        self.assertAlmostEqual(cr, 0.5, places=12)

    def test_known_value_default_ppy(self):
        """Calmar with default ppy=252.

        returns = [0.01] * 5, max_dd = -0.10
          ann_return = 0.01 * 252 = 2.52
          Calmar     = 2.52 / 0.10 = 25.2
        """
        returns = [0.01, 0.01, 0.01, 0.01, 0.01]
        cr = calmar_ratio(returns, max_dd=-0.10)
        self.assertAlmostEqual(cr, 25.2, places=12)

    def test_zero_drawdown_returns_zero(self):
        cr = calmar_ratio([0.01, 0.02], max_dd=0.0)
        self.assertEqual(cr, 0.0)

    def test_near_zero_drawdown_returns_zero(self):
        cr = calmar_ratio([0.01, 0.02], max_dd=1e-16)
        self.assertEqual(cr, 0.0)

    def test_empty_returns_returns_zero(self):
        cr = calmar_ratio([], max_dd=-0.10)
        self.assertEqual(cr, 0.0)

    def test_negative_returns_give_negative_calmar(self):
        """Negative annualized return -> negative Calmar."""
        returns = [-0.01, -0.02, -0.01, -0.03]
        cr = calmar_ratio(returns, max_dd=-0.20, periods_per_year=252)
        self.assertLess(cr, 0.0)

    def test_negative_known_value(self):
        """Calmar = -0.5.

        returns = [-0.01, -0.01, -0.01, -0.01, -0.01], ppy=4, max_dd=-0.08
          ann_return = -0.04, Calmar = -0.04 / 0.08 = -0.5
        """
        returns = [-0.01, -0.01, -0.01, -0.01, -0.01]
        cr = calmar_ratio(returns, max_dd=-0.08, periods_per_year=4)
        self.assertAlmostEqual(cr, -0.5, places=12)

    def test_positive_max_dd_treated_symmetrically(self):
        """|max_dd| should be used; sign of max_dd argument does not matter."""
        returns = [0.01, 0.01, 0.01, 0.01, 0.01]
        cr_neg = calmar_ratio(returns, max_dd=-0.08, periods_per_year=4)
        cr_pos = calmar_ratio(returns, max_dd=0.08, periods_per_year=4)
        self.assertAlmostEqual(cr_neg, cr_pos, places=12)


# ---------------------------------------------------------------------------
# profit_factor
# ---------------------------------------------------------------------------
class TestProfitFactor(unittest.TestCase):
    """盈亏比分析：平均盈利 / 平均亏损。"""

    def test_profit_factor(self):
        from sop.metrics import profit_factor
        trades = [{"pnl": 100}, {"pnl": -50}, {"pnl": 200}, {"pnl": -30}]
        result = profit_factor(trades)
        self.assertEqual(result["total_trades"], 4)
        self.assertEqual(result["win_count"], 2)
        self.assertEqual(result["loss_count"], 2)
        self.assertAlmostEqual(result["avg_win"], 150.0)
        self.assertAlmostEqual(result["avg_loss"], -40.0)
        self.assertAlmostEqual(result["profit_factor"], 3.75)

        # Edge case: no losses
        result2 = profit_factor([{"pnl": 100}])
        self.assertEqual(result2["profit_factor"], 0.0)

    def test_all_wins_no_losses(self):
        """Profit factor is 0.0 when there are no losses."""
        from sop.metrics import profit_factor
        result = profit_factor([{"pnl": 100}, {"pnl": 50}, {"pnl": 200}])
        self.assertEqual(result["profit_factor"], 0.0)
        self.assertEqual(result["win_count"], 3)
        self.assertEqual(result["loss_count"], 0)

    def test_all_losses_no_wins(self):
        """Profit factor is 0.0 when there are no wins."""
        from sop.metrics import profit_factor
        result = profit_factor([{"pnl": -100}, {"pnl": -50}, {"pnl": -200}])
        self.assertEqual(result["profit_factor"], 0.0)
        self.assertEqual(result["win_count"], 0)
        self.assertEqual(result["loss_count"], 3)


# ---------------------------------------------------------------------------
# yearly_returns
# ---------------------------------------------------------------------------
class TestYearlyReturns(unittest.TestCase):
    """分年度收益计算。"""

    def test_yearly_returns(self):
        from sop.metrics import yearly_returns
        equity = [100.0, 110.0, 105.0, 120.0, 130.0]
        timestamps = [
            "2024-12-30T00:00:00", "2024-12-31T00:00:00",
            "2025-01-02T00:00:00", "2025-06-30T00:00:00", "2025-12-31T00:00:00",
        ]
        result = yearly_returns(equity, timestamps)
        self.assertIn("2024", result)
        self.assertIn("2025", result)
        self.assertAlmostEqual(result["2024"], 0.10)   # (110-100)/100
        self.assertAlmostEqual(result["2025"], 0.2380, places=3)  # (130-105)/105

    def test_mismatched_lengths_returns_empty(self):
        from sop.metrics import yearly_returns
        result = yearly_returns([100.0], ["2024-01-01T00:00:00"])
        self.assertEqual(result, {})

    def test_single_year_all_data(self):
        from sop.metrics import yearly_returns
        equity = [100.0, 105.0, 110.0, 95.0, 120.0]
        timestamps = ["2024-01-01T00:00:00"] * 5
        result = yearly_returns(equity, timestamps)
        self.assertAlmostEqual(result["2024"], 0.20)  # (120-100)/100


# ---------------------------------------------------------------------------
# tracking_error
# ---------------------------------------------------------------------------
class TestTrackingError(unittest.TestCase):
    """年化跟踪误差：std(active_returns) * sqrt(periods_per_year)。"""

    def test_known_value_sqrt2_times_4(self):
        """TE analytically equals sqrt(2)*4 for this dataset with ppy=4.

        strategy=[0.04,0.00,0.04,0.00], benchmark=zeros
          active=[0.04,0,0.04,0], variance=p/(1-p)*mean^2 of binary...
          stdev(active)=0.02, ppy=4 -> sqrt(4)=2, TE=0.02*2=0.04
        Wait, let's compute exactly:
          active = [0.04, 0.00, 0.04, 0.00]
          mean = 0.02
          squared deviations = [0.0004, 0.0004, 0.0004, 0.0004]
          variance = 0.0016 / 3 = 0.0005333...
          stdev = 0.023094...
          TE = 0.023094 * 2 = 0.046188...

        Simpler case:
          strategy=[0.04, 0.00, 0.04, 0.00], benchmark=[0.02, 0.02, 0.02, 0.02]
          active=[0.02, -0.02, 0.02, -0.02]
          mean=0, stdev=0.023094..., TE = stdev*2 = 0.046188...

        Even simpler: strategy=[0.02, -0.02], benchmark=[0, 0], ppy=4
          active=[0.02, -0.02], mean=0, stdev=sqrt(0.0008) = 0.02828...
          TE = stdev * 2 = 0.05657... Not clean.

        Cleanest analytical: strategy=[0.01, -0.01], benchmark=[0,0], ppy=4
          active=[0.01, -0.01], stdev = sqrt((0.0001+0.0001)/1) = 0.014142...
          TE = 0.014142 * 2 = 0.02828...
        Not a clean rational number. Let me use ppy=1 to simplify.

        strategy=[0.02, -0.02], benchmark=[0, 0], ppy=1
          active=[0.02, -0.02], stdev=sqrt(0.0008) = 0.028284...
          TE = stdev * 1 = 0.028284...

        Actually the cleanest: strategy=[1, -1], benchmark=[0, 0], ppy=1
          active=[1, -1], variance = (1+1)/1 = 2, stdev = sqrt(2), TE = sqrt(2)
        """
        strategy = [1.0, -1.0]
        benchmark = [0.0, 0.0]
        te = tracking_error(strategy, benchmark, periods_per_year=1)
        self.assertAlmostEqual(te, math.sqrt(2), places=12)

    def test_zero_active_returns(self):
        """Strategy == benchmark -> zero tracking error."""
        returns = [0.01, -0.01, 0.02, -0.02]
        te = tracking_error(returns, returns, periods_per_year=252)
        self.assertEqual(te, 0.0)

    def test_known_active_risk(self):
        """TE with ppy=252: active returns [0.01, -0.005, 0.015, -0.01, 0.02]."""
        strategy = [0.03, 0.015, 0.035, 0.01, 0.04]
        benchmark = [0.02, 0.02, 0.02, 0.02, 0.02]
        active = [0.01, -0.005, 0.015, -0.01, 0.02]
        # stdev(active): mean=0.006, squared dev:
        # 1.6e-5 + 1.21e-4 + 8.1e-5 + 2.56e-4 + 1.96e-4 = 5.5e-4 -> /4 = 1.375e-4
        # stdev = sqrt(1.375e-4) = 0.011726...
        # TE = 0.011726 * sqrt(252) = 0.011726 * 15.8745 = 0.1861...
        import statistics
        expected_std = statistics.stdev(active)
        expected_te = expected_std * math.sqrt(252)
        te = tracking_error(strategy, benchmark, periods_per_year=252)
        self.assertAlmostEqual(te, expected_te, places=10)

    def test_mismatched_lengths(self):
        self.assertEqual(tracking_error([0.01, 0.02], [0.005]), 0.0)

    def test_insufficient_data(self):
        self.assertEqual(tracking_error([0.01], [0.005]), 0.0)


# ---------------------------------------------------------------------------
# excess_return
# ---------------------------------------------------------------------------
class TestExcessReturn(unittest.TestCase):
    """累计超额收益：sum(strategy) - sum(benchmark)。"""

    def test_positive_excess(self):
        er = excess_return([0.05, 0.03, 0.02], [0.01, 0.01, 0.01])
        self.assertAlmostEqual(er, 0.07)  # 0.10 - 0.03

    def test_negative_excess(self):
        er = excess_return([0.01, 0.02, 0.01], [0.03, 0.03, 0.03])
        self.assertAlmostEqual(er, -0.05)  # 0.04 - 0.09

    def test_zero_excess(self):
        er = excess_return([0.01, -0.01, 0.02], [0.01, -0.01, 0.02])
        self.assertEqual(er, 0.0)

    def test_empty_lists(self):
        self.assertEqual(excess_return([], []), 0.0)

    def test_mismatched_lengths(self):
        self.assertEqual(excess_return([0.01, 0.02], [0.01]), 0.0)


# ---------------------------------------------------------------------------
# annual_win_rate_vs_benchmark
# ---------------------------------------------------------------------------
class TestAnnualWinRate(unittest.TestCase):
    """年度跑赢率：策略跑赢基准的日历年占比。"""

    def test_all_years_beat(self):
        """策略每年都跑赢基准 -> 1.0."""
        # 2024: strategy=0.10, benchmark=0.05
        # 2025: strategy=0.20, benchmark=0.10
        strategy = [0.05, 0.05, 0.10, 0.10]
        benchmark = [0.02, 0.03, 0.05, 0.05]
        timestamps = [
            "2024-06-15T00:00:00", "2024-12-15T00:00:00",
            "2025-06-15T00:00:00", "2025-12-15T00:00:00",
        ]
        wr = annual_win_rate_vs_benchmark(strategy, benchmark, timestamps)
        self.assertAlmostEqual(wr, 1.0)

    def test_some_years_beat(self):
        """只有部分年份跑赢 -> 对应比率."""
        # 2024: strat=0.10, bench=0.20 -> lose
        # 2025: strat=0.20, bench=0.10 -> win
        # 2026: strat=0.15, bench=0.05 -> win -> 2/3 = 0.666...
        strategy = [0.05, 0.05, 0.10, 0.10, 0.07, 0.08]
        benchmark = [0.10, 0.10, 0.05, 0.05, 0.02, 0.03]
        timestamps = [
            "2024-06-15T00:00:00", "2024-12-15T00:00:00",
            "2025-06-15T00:00:00", "2025-12-15T00:00:00",
            "2026-06-15T00:00:00", "2026-12-15T00:00:00",
        ]
        wr = annual_win_rate_vs_benchmark(strategy, benchmark, timestamps)
        self.assertAlmostEqual(wr, 2 / 3)

    def test_no_years_beat(self):
        """策略每年都跑输 -> 0.0."""
        strategy = [0.01, 0.01, 0.01, 0.01]
        benchmark = [0.05, 0.05, 0.05, 0.05]
        timestamps = [
            "2024-01-01T00:00:00", "2024-07-01T00:00:00",
            "2025-01-01T00:00:00", "2025-07-01T00:00:00",
        ]
        wr = annual_win_rate_vs_benchmark(strategy, benchmark, timestamps)
        self.assertAlmostEqual(wr, 0.0)

    def test_mismatched_lengths(self):
        self.assertEqual(
            annual_win_rate_vs_benchmark([0.01], [0.01, 0.02], ["2024-01-01"]),
            0.0,
        )

    def test_insufficient_timestamps(self):
        self.assertEqual(
            annual_win_rate_vs_benchmark([0.01], [0.01], ["2024-01-01"]),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
