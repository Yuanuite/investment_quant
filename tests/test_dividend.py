"""Dividend processing tests for sop.dividend.

Tests the three-key-date lifecycle (register_date / ex_date / pay_date)
and edge cases for DividendProcessor.  Uses unittest (standard library,
zero external dependencies).
"""
from __future__ import annotations

import unittest

from sop.dividend import DividendInfo, DividendProcessor


# ---------------------------------------------------------------------------
# Stocks used across test methods
# ---------------------------------------------------------------------------
SZ_000001 = "sz.000001"
SH_600000 = "sh.600000"
SH_600519 = "sh.600519"

# ---------------------------------------------------------------------------
# Test base — common dividend data
# ---------------------------------------------------------------------------

class _DividendTestBase(unittest.TestCase):
    """Provides a factory for mock dividend data and positions."""

    @staticmethod
    def _make_div(
        code: str,
        ex_date: str,
        register_date: str,
        pay_date: str,
        cash_div: float = 0.0,
        stk_div: float = 0.0,
    ) -> DividendInfo:
        return DividendInfo(
            code=code,
            ex_date=ex_date,
            register_date=register_date,
            pay_date=pay_date,
            cash_div=cash_div,
            stk_div=stk_div,
        )

    @staticmethod
    def _make_position(shares: float = 1000.0, cost_basis: float = 10000.0) -> dict:
        return {"shares": shares, "cost_basis": cost_basis}


# ===================================================================
# process_before_market — stock dividend (送股)
# ===================================================================

class TestProcessBeforeMarketStockDividend(_DividendTestBase):
    """On ex_date, stock dividend shares are credited before market opens.

    Shares increase by stk_div * current shares; total cost_basis stays
    the same (per-share cost decreases).
    """

    def setUp(self):
        div = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            stk_div=0.3,       # 30% 送股
            cash_div=0.0,
        )
        self.proc = DividendProcessor({SZ_000001: [div]})

    def test_shares_increased_by_stk_div(self):
        """1000 shares * 0.3 = 300 added => 1300 shares."""
        positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 1300.0)
        self.assertIn(SZ_000001, result)
        self.assertAlmostEqual(result[SZ_000001]["added_shares"], 300.0)

    def test_cost_basis_unchanged(self):
        """Total cost_basis does not change when stock dividend is credited."""
        positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}
        self.proc.process_before_market("2024-07-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 10000.0)

    def test_new_cost_basis_in_result(self):
        """Result dict reflects unchanged cost_basis."""
        positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertAlmostEqual(result[SZ_000001]["new_cost_basis"], 10000.0)

    def test_zero_stk_div_no_change(self):
        """Dividend with stk_div=0.0 does not add shares."""
        div0 = self._make_div(
            code=SH_600000,
            ex_date="2024-08-01",
            register_date="2024-07-31",
            pay_date="2024-08-10",
            stk_div=0.0,
        )
        proc = DividendProcessor({SH_600000: [div0]})
        positions = {SH_600000: self._make_position(shares=500.0, cost_basis=8000.0)}
        proc.process_before_market("2024-08-01", positions)
        self.assertAlmostEqual(positions[SH_600000]["shares"], 500.0)

    def test_multiple_codes_processed(self):
        """Two stocks with ex_date on same day both receive stock dividends."""
        div_a = self._make_div(
            code=SZ_000001, ex_date="2024-07-10",
            register_date="2024-07-09", pay_date="2024-07-15",
            stk_div=0.5,
        )
        div_b = self._make_div(
            code=SH_600000, ex_date="2024-07-10",
            register_date="2024-07-09", pay_date="2024-07-15",
            stk_div=0.2,
        )
        proc = DividendProcessor({SZ_000001: [div_a], SH_600000: [div_b]})
        positions = {
            SZ_000001: self._make_position(shares=200.0, cost_basis=5000.0),
            SH_600000: self._make_position(shares=1000.0, cost_basis=20000.0),
        }
        result = proc.process_before_market("2024-07-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 300.0)
        self.assertAlmostEqual(positions[SH_600000]["shares"], 1200.0)
        self.assertIn(SZ_000001, result)
        self.assertIn(SH_600000, result)
        self.assertAlmostEqual(result[SZ_000001]["added_shares"], 100.0)
        self.assertAlmostEqual(result[SH_600000]["added_shares"], 200.0)


# ===================================================================
# process_before_market — not ex_date (非除权日跳过)
# ===================================================================

class TestProcessBeforeMarketNoDividendDate(_DividendTestBase):
    """When the given date is not an ex_date, nothing happens."""

    def setUp(self):
        div = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            stk_div=0.3,
        )
        self.proc = DividendProcessor({SZ_000001: [div]})

    def test_date_before_ex_date_returns_empty(self):
        positions = {SZ_000001: self._make_position(shares=1000.0)}
        result = self.proc.process_before_market("2024-07-09", positions)
        self.assertEqual(result, {})

    def test_date_after_ex_date_returns_empty(self):
        positions = {SZ_000001: self._make_position(shares=1000.0)}
        result = self.proc.process_before_market("2024-07-11", positions)
        self.assertEqual(result, {})

    def test_unrelated_date_returns_empty(self):
        positions = {SZ_000001: self._make_position(shares=1000.0)}
        result = self.proc.process_before_market("2024-01-01", positions)
        self.assertEqual(result, {})

    def test_position_not_in_dividend_data_returns_empty(self):
        """A stock held but with no dividend data is skipped."""
        positions = {SH_600519: self._make_position(shares=500.0)}
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertEqual(result, {})

    def test_zero_shares_position_skipped(self):
        """A position with shares <= 0 is skipped even on ex_date."""
        positions = {SZ_000001: self._make_position(shares=0.0)}
        # Explicitly add price so the dict is non-empty aside from shares=0
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertEqual(result, {})

    def test_negative_shares_position_skipped(self):
        """Negative shares (short) are skipped — no stock dividend credited."""
        positions = {SZ_000001: self._make_position(shares=-100.0)}
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertEqual(result, {})


# ===================================================================
# process_after_market — cash dividend on pay_date (派息日现金发放)
# ===================================================================

class TestProcessAfterMarketCashDividend(_DividendTestBase):
    """On pay_date, cash increases by shares_on_register * cash_div."""

    def setUp(self):
        self.div = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            cash_div=0.5,       # 每股派息 0.5 元
            stk_div=0.0,
        )
        self.proc = DividendProcessor({SZ_000001: [self.div]})
        self.positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}

    def test_cash_increased_on_pay_date(self):
        """1000 shares * 0.5 = 500 cash added."""
        # First capture on register_date
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)
        # Then pay on pay_date
        new_cash, records = self.proc.process_after_market(
            "2024-07-15", self.positions, 10000.0,
        )
        self.assertAlmostEqual(new_cash, 10500.0)

    def test_paid_record_contains_cash_received(self):
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)
        _new_cash, records = self.proc.process_after_market(
            "2024-07-15", self.positions, 10000.0,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["action"], "paid")
        self.assertAlmostEqual(records[0]["cash_received"], 500.0)

    def test_changing_position_after_register_uses_captured_shares(self):
        """Shares traded away after register_date still receive dividend."""
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)
        # Sell 200 shares after register date
        self.positions[SZ_000001]["shares"] = 800.0
        new_cash, _records = self.proc.process_after_market(
            "2024-07-15", self.positions, 10000.0,
        )
        # Still 1000 * 0.5 = 500 because capture happened at register
        self.assertAlmostEqual(new_cash, 10500.0)

    def test_multiple_dividends_same_pay_date(self):
        """Two stocks paying on same date both contribute cash."""
        div_a = self._make_div(
            code=SZ_000001, ex_date="2024-07-10",
            register_date="2024-07-09", pay_date="2024-07-15",
            cash_div=0.5,
        )
        div_b = self._make_div(
            code=SH_600000, ex_date="2024-07-11",
            register_date="2024-07-10", pay_date="2024-07-15",
            cash_div=1.0,
        )
        proc = DividendProcessor({SZ_000001: [div_a], SH_600000: [div_b]})
        pos_a = {SZ_000001: self._make_position(shares=1000.0)}
        pos_b = {SH_600000: self._make_position(shares=500.0)}

        # Register dates
        proc.process_after_market("2024-07-09", pos_a | pos_b, 5000.0)
        proc.process_after_market("2024-07-10", pos_a | pos_b, 5000.0)

        # Pay date — both pay out
        new_cash, records = proc.process_after_market(
            "2024-07-15", pos_a | pos_b, 5000.0,
        )
        # 1000*0.5 + 500*1.0 = 500 + 500 = 1000
        self.assertAlmostEqual(new_cash, 6000.0)
        self.assertEqual(len(records), 2)


# ===================================================================
# process_after_market — register_date capture (登记日捕获)
# ===================================================================

class TestProcessAfterMarketRegisterCapture(_DividendTestBase):
    """On register_date, the share count is captured for later payment."""

    def setUp(self):
        self.div = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            cash_div=0.5,
            stk_div=0.0,
        )
        self.proc = DividendProcessor({SZ_000001: [self.div]})
        self.positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}

    def test_capture_on_register_date_produces_record(self):
        _new_cash, records = self.proc.process_after_market(
            "2024-07-09", self.positions, 10000.0,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["action"], "captured")
        self.assertEqual(records[0]["code"], SZ_000001)

    def test_capture_saves_current_share_count(self):
        _new_cash, records = self.proc.process_after_market(
            "2024-07-09", self.positions, 10000.0,
        )
        self.assertAlmostEqual(records[0]["shares_on_register"], 1000.0)

    def test_capture_once_only(self):
        """Calling register_date twice does not overwrite captured shares.

        The ``_pending`` dict stores the first snapshot.  A second call
        still appends a log record but the pay_date uses the ORIGINAL
        capture, not a later one.
        """
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)

        # Second call on register_date with different share count
        self.positions[SZ_000001]["shares"] = 9999.0
        _new_cash, records = self.proc.process_after_market(
            "2024-07-09", self.positions, 10000.0,
        )
        # A "captured" record is still appended (production code logs it)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["action"], "captured")

        # Pay date — must use 1000 (original capture), not 9999
        new_cash, _r = self.proc.process_after_market(
            "2024-07-15", self.positions, 10000.0,
        )
        # 1000 * 0.5 = 500 added; if _pending was overwritten it would be 4999.5
        self.assertAlmostEqual(new_cash, 10500.0)

    def test_captured_metadata_in_record(self):
        _new_cash, records = self.proc.process_after_market(
            "2024-07-09", self.positions, 10000.0,
        )
        r = records[0]
        self.assertEqual(r["ex_date"], "2024-07-10")
        self.assertEqual(r["register_date"], "2024-07-09")
        self.assertEqual(r["pay_date"], "2024-07-15")
        self.assertAlmostEqual(r["cash_div"], 0.5)
        self.assertAlmostEqual(r["stk_div"], 0.0)

    def test_no_cash_change_on_register_date(self):
        """Register_date only captures — no cash changes hands."""
        new_cash, _records = self.proc.process_after_market(
            "2024-07-09", self.positions, 10000.0,
        )
        self.assertAlmostEqual(new_cash, 10000.0)


# ===================================================================
# process_after_market — cost_basis adjustment (成本调整)
# ===================================================================

class TestProcessAfterMarketCostBasisAdjustment(_DividendTestBase):
    """On pay_date, total cost_basis is reduced by cash dividend amount
    (return of capital)."""

    def setUp(self):
        self.div = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            cash_div=0.5,
            stk_div=0.0,
        )
        self.proc = DividendProcessor({SZ_000001: [self.div]})
        self.positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}

    def test_cost_basis_reduced_by_cash_dividend(self):
        """10000 - (1000 * 0.5) = 9500."""
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)
        self.proc.process_after_market("2024-07-15", self.positions, 10000.0)
        self.assertAlmostEqual(self.positions[SZ_000001]["cost_basis"], 9500.0)

    def test_cost_basis_never_goes_below_zero(self):
        """If cash dividend exceeds cost_basis, cost_basis floors at 0."""
        low_cost_pos = {SZ_000001: self._make_position(shares=1000.0, cost_basis=200.0)}
        self.proc.process_after_market("2024-07-09", low_cost_pos, 10000.0)
        self.proc.process_after_market("2024-07-15", low_cost_pos, 10000.0)
        # 200 - 500 would be negative, but floor is 0
        self.assertAlmostEqual(low_cost_pos[SZ_000001]["cost_basis"], 0.0)

    def test_cost_basis_stays_zero_when_already_zero(self):
        """If cost_basis is already 0, it remains 0."""
        zero_cost_pos = {SZ_000001: self._make_position(shares=1000.0, cost_basis=0.0)}
        self.proc.process_after_market("2024-07-09", zero_cost_pos, 10000.0)
        self.proc.process_after_market("2024-07-15", zero_cost_pos, 10000.0)
        self.assertAlmostEqual(zero_cost_pos[SZ_000001]["cost_basis"], 0.0)

    def test_cost_basis_only_adjusted_when_position_still_held(self):
        """If the position is closed (code not in positions), cost_basis is
        not adjusted (but cash is still received)."""
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)
        # Position closed before pay_date
        new_cash, _records = self.proc.process_after_market(
            "2024-07-15", {}, 10000.0,
        )
        self.assertAlmostEqual(new_cash, 10500.0)

    def test_cost_basis_in_record(self):
        """Result record includes cash_received metadata."""
        self.proc.process_after_market("2024-07-09", self.positions, 10000.0)
        _new_cash, records = self.proc.process_after_market(
            "2024-07-15", self.positions, 10000.0,
        )
        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0]["cash_received"], 500.0)


# ===================================================================
# get_upcoming — returns correct dividends (即将派息查询)
# ===================================================================

class TestGetUpcomingReturnsCorrectDividends(_DividendTestBase):
    """get_upcoming returns dividends where register_date <= date < pay_date."""

    def setUp(self):
        self.div_pending = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            cash_div=0.5,
        )
        self.div_future = self._make_div(
            code=SH_600000,
            ex_date="2024-08-05",
            register_date="2024-08-01",
            pay_date="2024-08-10",
            cash_div=1.0,
        )
        self.div_past = self._make_div(
            code=SH_600519,
            ex_date="2024-06-20",
            register_date="2024-06-18",
            pay_date="2024-06-25",
            cash_div=2.0,
        )
        self.proc = DividendProcessor({
            SZ_000001: [self.div_pending],
            SH_600000: [self.div_future],
            SH_600519: [self.div_past],
        })

    def test_pending_dividend_included(self):
        """After register_date, before pay_date: included."""
        upcoming = self.proc.get_upcoming("2024-07-14")
        self.assertIn(self.div_pending, upcoming)

    def test_future_dividend_excluded(self):
        """Before register_date: excluded."""
        upcoming = self.proc.get_upcoming("2024-07-31")
        self.assertNotIn(self.div_future, upcoming)

    def test_past_dividend_excluded(self):
        """After pay_date: excluded."""
        upcoming = self.proc.get_upcoming("2024-06-30")
        self.assertNotIn(self.div_past, upcoming)

    def test_exact_register_date_included(self):
        """date == register_date: included (register_date <= date)."""
        upcoming = self.proc.get_upcoming("2024-07-09")
        self.assertIn(self.div_pending, upcoming)

    def test_exact_pay_date_excluded(self):
        """date == pay_date: excluded (date < pay_date fails)."""
        upcoming = self.proc.get_upcoming("2024-07-15")
        self.assertNotIn(self.div_pending, upcoming)

    def test_no_dividends_for_empty_date(self):
        """Date before all registration dates returns empty."""
        upcoming = self.proc.get_upcoming("2024-01-01")
        self.assertEqual(upcoming, [])

    def test_multiple_pending_dividends(self):
        """Multiple dividends in the pending window are all returned."""
        div_other = self._make_div(
            code=SH_600000,
            ex_date="2024-07-12",
            register_date="2024-07-08",
            pay_date="2024-07-20",
            cash_div=0.3,
        )
        self.proc._data[SH_600000].append(div_other)
        upcoming = self.proc.get_upcoming("2024-07-14")
        self.assertIn(self.div_pending, upcoming)
        self.assertIn(div_other, upcoming)

    def test_dividend_just_paid_excluded(self):
        """Pay date just passed: not in upcoming."""
        # div_pending pays on 2024-07-15; check on 2024-07-16
        upcoming = self.proc.get_upcoming("2024-07-16")
        self.assertNotIn(self.div_pending, upcoming)


# ===================================================================
# Empty dividend data — graceful handling (空数据容错)
# ===================================================================

class TestEmptyDividendDataGraceful(_DividendTestBase):
    """Processor with no dividend data handles any call gracefully."""

    def setUp(self):
        self.proc = DividendProcessor({})

    def test_process_before_market_empty_positions(self):
        result = self.proc.process_before_market("2024-07-10", {})
        self.assertEqual(result, {})

    def test_process_before_market_with_positions(self):
        """Held positions with no dividend data => no action."""
        positions = {SZ_000001: self._make_position(shares=1000.0)}
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertEqual(result, {})

    def test_process_after_market_empty_positions(self):
        new_cash, records = self.proc.process_after_market("2024-07-09", {}, 10000.0)
        self.assertAlmostEqual(new_cash, 10000.0)
        self.assertEqual(records, [])

    def test_process_after_market_with_positions(self):
        positions = {SZ_000001: self._make_position(shares=1000.0)}
        new_cash, records = self.proc.process_after_market("2024-07-09", positions, 10000.0)
        self.assertAlmostEqual(new_cash, 10000.0)
        self.assertEqual(records, [])

    def test_get_upcoming_returns_empty_list(self):
        self.assertEqual(self.proc.get_upcoming("2024-07-10"), [])

    def test_repeated_calls_no_side_effects(self):
        """Calling methods repeatedly on empty processor is safe."""
        for _ in range(5):
            self.assertEqual(self.proc.process_before_market("2024-07-10", {}), {})
            cash, recs = self.proc.process_after_market("2024-07-10", {}, 1000.0)
            self.assertAlmostEqual(cash, 1000.0)
            self.assertEqual(self.proc.get_upcoming("2024-07-10"), [])


# ===================================================================
# Full lifecycle — register -> ex -> pay 完整流程
# ===================================================================

class TestFullLifecycle(_DividendTestBase):
    """End-to-end lifecycle: register_date capture -> ex_date stock dividend
    -> pay_date cash dividend.  Verifies shares, cost_basis, and cash
    at each stage."""

    def setUp(self):
        # A dividend with both stock dividend and cash dividend
        self.div = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            cash_div=0.5,    # 每股 0.5 元
            stk_div=0.3,     # 30% 送股
        )
        self.proc = DividendProcessor({SZ_000001: [self.div]})

    def test_full_lifecycle(self):
        """Verify cash, shares, and cost_basis at each stage."""
        positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=10000.0)}
        cash = 5000.0

        # ---- Day 1: register_date (2024-07-09) --------------------------
        cash, records = self.proc.process_after_market("2024-07-09", positions, cash)
        self.assertAlmostEqual(cash, 5000.0, msg="cash unchanged on register date")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["action"], "captured")
        self.assertAlmostEqual(records[0]["shares_on_register"], 1000.0)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 1000.0,
                               msg="shares unchanged on register date")
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 10000.0,
                               msg="cost_basis unchanged on register date")

        # ---- Day 2: ex_date (2024-07-10) ---------------------------------
        result = self.proc.process_before_market("2024-07-10", positions)
        self.assertIn(SZ_000001, result)
        # Stock dividend: 1000 * 0.3 = 300 shares added
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 1300.0,
                               msg="shares increased after ex_date")
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 10000.0,
                               msg="cost_basis unchanged after ex_date")
        self.assertAlmostEqual(result[SZ_000001]["added_shares"], 300.0)

        # After market on ex_date: register is passed, no action expected
        # (already captured, not pay_date yet)
        cash, records = self.proc.process_after_market("2024-07-10", positions, cash)
        self.assertAlmostEqual(cash, 5000.0, msg="cash unchanged on ex_date")
        # No capture (already captured), no pay (not pay_date)
        self.assertEqual(len(records), 0)

        # ---- Between ex_date and pay_date: trade some shares -------------
        # Sell 200 shares — pay_date should still use captured 1000 shares
        positions[SZ_000001]["shares"] = 1100.0

        # Verify upcoming dividend shows in cash planning
        upcoming = self.proc.get_upcoming("2024-07-14")
        self.assertIn(self.div, upcoming)
        self.assertEqual(len(upcoming), 1)

        # ---- Day 3: pay_date (2024-07-15) --------------------------------
        cash, records = self.proc.process_after_market("2024-07-15", positions, cash)
        # Cash dividend: 1000 (captured) * 0.5 = 500
        self.assertAlmostEqual(cash, 5500.0, msg="cash increased by dividend on pay_date")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["action"], "paid")
        self.assertAlmostEqual(records[0]["cash_received"], 500.0)
        self.assertAlmostEqual(records[0]["shares_on_register"], 1000.0)
        # Cost_basis reduced by cash dividend: 10000 - 500 = 9500
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 9500.0,
                               msg="cost_basis reduced on pay_date")
        # Shares unchanged by cash dividend
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 1100.0,
                               msg="shares unchanged on pay_date")

        # Verify dividend is no longer upcoming
        upcoming = self.proc.get_upcoming("2024-07-16")
        self.assertNotIn(self.div, upcoming)
        self.assertEqual(len(upcoming), 0)

        # ---- After pay_date: no more pending dividends --------------------
        cash, records = self.proc.process_after_market("2024-07-16", positions, cash)
        self.assertAlmostEqual(cash, 5500.0)
        self.assertEqual(len(records), 0)

    def test_full_lifecycle_zero_cash_div(self):
        """Lifecycle with only stock dividend (stk_div > 0, cash_div = 0)."""
        div = self._make_div(
            code=SZ_000001,
            ex_date="2024-08-10",
            register_date="2024-08-09",
            pay_date="2024-08-15",
            cash_div=0.0,
            stk_div=0.5,
        )
        proc = DividendProcessor({SZ_000001: [div]})
        positions = {SZ_000001: self._make_position(shares=200.0, cost_basis=5000.0)}
        cash = 3000.0

        cash, _records = proc.process_after_market("2024-08-09", positions, cash)
        self.assertAlmostEqual(cash, 3000.0)

        proc.process_before_market("2024-08-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 300.0)
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 5000.0)

        # pay_date with zero cash_div: no cash distributed
        cash, records = proc.process_after_market("2024-08-15", positions, cash)
        self.assertAlmostEqual(cash, 3000.0, msg="cash unchanged with zero cash_div")
        # Pay record should NOT be emitted when cash_div <= 0
        paid = [r for r in records if r["action"] == "paid"]
        self.assertEqual(len(paid), 0)

    def test_full_lifecycle_only_cash_div(self):
        """Lifecycle with only cash dividend (stk_div = 0, cash_div > 0)."""
        div = self._make_div(
            code=SZ_000001,
            ex_date="2024-09-10",
            register_date="2024-09-09",
            pay_date="2024-09-15",
            cash_div=1.2,
            stk_div=0.0,
        )
        proc = DividendProcessor({SZ_000001: [div]})
        positions = {SZ_000001: self._make_position(shares=500.0, cost_basis=8000.0)}
        cash = 4000.0

        # Register
        cash, _records = proc.process_after_market("2024-09-09", positions, cash)
        self.assertAlmostEqual(cash, 4000.0)

        # Ex-date: no stock dividend, so shares unchanged
        proc.process_before_market("2024-09-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 500.0)
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 8000.0)

        # Pay
        cash, records = proc.process_after_market("2024-09-15", positions, cash)
        self.assertAlmostEqual(cash, 4600.0)  # 4000 + 500*1.2
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 7400.0)  # 8000 - 600
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["action"], "paid")
        self.assertAlmostEqual(records[0]["cash_received"], 600.0)

    def test_multiple_dividends_lifecycle(self):
        """Two overlapping dividend cycles for the same stock."""
        div1 = self._make_div(
            code=SZ_000001,
            ex_date="2024-07-10",
            register_date="2024-07-09",
            pay_date="2024-07-15",
            cash_div=0.5,
            stk_div=0.0,
        )
        div2 = self._make_div(
            code=SZ_000001,
            ex_date="2024-08-10",
            register_date="2024-08-08",
            pay_date="2024-08-15",
            cash_div=0.3,
            stk_div=0.2,
        )
        proc = DividendProcessor({SZ_000001: [div1, div2]})
        positions = {SZ_000001: self._make_position(shares=1000.0, cost_basis=15000.0)}
        cash = 10000.0

        # -- Cycle 1: register -> ex (no stk) -> pay --
        cash, _r = proc.process_after_market("2024-07-09", positions, cash)
        proc.process_before_market("2024-07-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 1000.0)
        cash, _r = proc.process_after_market("2024-07-15", positions, cash)
        self.assertAlmostEqual(cash, 10500.0)
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 14500.0)

        # -- Cycle 2: register -> ex (20% stock div) -> pay --
        cash, _r = proc.process_after_market("2024-08-08", positions, cash)
        # Shares captured: still 1000 at this point
        proc.process_before_market("2024-08-10", positions)
        self.assertAlmostEqual(positions[SZ_000001]["shares"], 1200.0)  # 1000 + 200
        # cost_basis unchanged by stock div
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 14500.0)
        cash, records = proc.process_after_market("2024-08-15", positions, cash)
        # Cash from div2: 1000 (captured at register) * 0.3 = 300
        self.assertAlmostEqual(cash, 10800.0)
        # cost_basis: 14500 - 300 = 14200
        self.assertAlmostEqual(positions[SZ_000001]["cost_basis"], 14200.0)
        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0]["cash_received"], 300.0)


if __name__ == "__main__":
    unittest.main()
