"""Trading calendar tests.

Two test modes:
  - Fallback: _ALL_TRADING_DAYS cleared → weekday-based logic (no holiday data).
    Used for algorithm-correctness tests (weekend skipping, month rollover).
  - Populated: _ALL_TRADING_DAYS filled with known trading dates → whitelist mode.
    Used for holiday-awareness tests (CNY, National Day, Labour Day).

The lru_cache on is_trading_day is cleared in setUp to avoid cross-test
contamination between state changes.
"""
import unittest

import sop.calendar as _cal


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------

class _FallbackTestBase(unittest.TestCase):
    """Clear calendar state → weekday-based fallback.  No holiday awareness."""

    def setUp(self):
        self._saved_trading = set(_cal._ALL_TRADING_DAYS)
        self._saved_holidays = set(_cal._STATIC_HOLIDAYS)
        self._saved_loaded = _cal._CALENDAR_LOADED
        _cal._ALL_TRADING_DAYS.clear()
        _cal._STATIC_HOLIDAYS.clear()
        _cal._CALENDAR_LOADED = True
        _cal.is_trading_day.cache_clear()

    def tearDown(self):
        _cal._ALL_TRADING_DAYS.update(self._saved_trading)
        _cal._STATIC_HOLIDAYS.update(self._saved_holidays)
        _cal._CALENDAR_LOADED = self._saved_loaded
        _cal.is_trading_day.cache_clear()


class _PopulatedTestBase(unittest.TestCase):
    """Populate _ALL_TRADING_DAYS with a known set → whitelist mode.

    Trading dates chosen from 2024 baostock data.  Any date NOT in the set
    is treated as a non-trading day.
    """

    TRADING_2024: set[str] = {
        # Jan 2024
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
        "2024-01-12", "2024-01-15", "2024-01-16", "2024-01-17",
        "2024-01-18", "2024-01-19", "2024-01-22", "2024-01-23",
        "2024-01-24", "2024-01-25", "2024-01-26", "2024-01-29",
        "2024-01-30", "2024-01-31",
        # Feb 2024 (note: Feb 8 last day before CNY, Feb 9-17 closed)
        "2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06",
        "2024-02-07", "2024-02-08",
        "2024-02-19", "2024-02-20", "2024-02-21", "2024-02-22",
        "2024-02-23", "2024-02-26", "2024-02-27", "2024-02-28",
        "2024-02-29",
        # Mar 2024
        "2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06",
        "2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12",
        "2024-03-13", "2024-03-14", "2024-03-15", "2024-03-18",
        "2024-03-19", "2024-03-20", "2024-03-21", "2024-03-22",
        "2024-03-25", "2024-03-26", "2024-03-27", "2024-03-28",
        "2024-03-29",
        # Apr 2024 (Apr 4-5 Qingming closed)
        "2024-04-01", "2024-04-02", "2024-04-03",
        "2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11",
        "2024-04-12", "2024-04-15", "2024-04-16", "2024-04-17",
        "2024-04-18", "2024-04-19", "2024-04-22", "2024-04-23",
        "2024-04-24", "2024-04-25", "2024-04-26", "2024-04-29",
        "2024-04-30",
        # May 2024 (May 1-3 Labour Day closed)
        "2024-05-06", "2024-05-07", "2024-05-08", "2024-05-09",
        "2024-05-10", "2024-05-13", "2024-05-14", "2024-05-15",
        "2024-05-16", "2024-05-17", "2024-05-20", "2024-05-21",
        "2024-05-22", "2024-05-23", "2024-05-24", "2024-05-27",
        "2024-05-28", "2024-05-29", "2024-05-30", "2024-05-31",
        # Jun 2024 (Jun 10 Dragon Boat closed)
        "2024-06-03", "2024-06-04", "2024-06-05", "2024-06-06",
        "2024-06-07",
        "2024-06-11", "2024-06-12", "2024-06-13", "2024-06-14",
        "2024-06-17", "2024-06-18", "2024-06-19", "2024-06-20",
        "2024-06-21", "2024-06-24", "2024-06-25", "2024-06-26",
        "2024-06-27", "2024-06-28",
    }

    TRADING_2024_Q3Q4: set[str] = {
        # Jul 2024
        "2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04",
        "2024-07-05", "2024-07-08", "2024-07-09", "2024-07-10",
        "2024-07-11", "2024-07-12", "2024-07-15", "2024-07-16",
        "2024-07-17", "2024-07-18", "2024-07-19", "2024-07-22",
        "2024-07-23", "2024-07-24", "2024-07-25", "2024-07-26",
        "2024-07-29", "2024-07-30", "2024-07-31",
        # Aug 2024
        "2024-08-01", "2024-08-02", "2024-08-05", "2024-08-06",
        "2024-08-07", "2024-08-08", "2024-08-09", "2024-08-12",
        "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16",
        "2024-08-19", "2024-08-20", "2024-08-21", "2024-08-22",
        "2024-08-23", "2024-08-26", "2024-08-27", "2024-08-28",
        "2024-08-29", "2024-08-30",
        # Sep 2024 (Sep 16-17 Mid-Autumn closed)
        "2024-09-02", "2024-09-03", "2024-09-04", "2024-09-05",
        "2024-09-06", "2024-09-09", "2024-09-10", "2024-09-11",
        "2024-09-12", "2024-09-13",
        "2024-09-18", "2024-09-19", "2024-09-20", "2024-09-23",
        "2024-09-24", "2024-09-25", "2024-09-26", "2024-09-27",
        "2024-09-30",
        # Oct 2024 (Oct 1-7 National Day closed)
        "2024-10-08", "2024-10-09", "2024-10-10", "2024-10-11",
        "2024-10-14", "2024-10-15", "2024-10-16", "2024-10-17",
        "2024-10-18", "2024-10-21", "2024-10-22", "2024-10-23",
        "2024-10-24", "2024-10-25", "2024-10-28", "2024-10-29",
        "2024-10-30", "2024-10-31",
        # Nov 2024
        "2024-11-01", "2024-11-04", "2024-11-05", "2024-11-06",
        "2024-11-07", "2024-11-08", "2024-11-11", "2024-11-12",
        "2024-11-13", "2024-11-14", "2024-11-15", "2024-11-18",
        "2024-11-19", "2024-11-20", "2024-11-21", "2024-11-22",
        "2024-11-25", "2024-11-26", "2024-11-27", "2024-11-28",
        "2024-11-29",
        # Dec 2024
        "2024-12-02", "2024-12-03", "2024-12-04", "2024-12-05",
        "2024-12-06", "2024-12-09", "2024-12-10", "2024-12-11",
        "2024-12-12", "2024-12-13", "2024-12-16", "2024-12-17",
        "2024-12-18", "2024-12-19", "2024-12-20", "2024-12-23",
        "2024-12-24", "2024-12-25", "2024-12-26", "2024-12-27",
        "2024-12-30", "2024-12-31",
    }

    TRADING_2025_JAN: set[str] = {
        "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07",
        "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13",
        "2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17",
        "2025-01-20", "2025-01-21", "2025-01-22", "2025-01-23",
        "2025-01-24", "2025-01-27",
        # Jan 28-31 closed for CNY 2025
    }

    ALL_TRADING = (
        TRADING_2024 | TRADING_2024_Q3Q4 | TRADING_2025_JAN
    )

    def setUp(self):
        self._saved_trading = set(_cal._ALL_TRADING_DAYS)
        self._saved_holidays = set(_cal._STATIC_HOLIDAYS)
        self._saved_loaded = _cal._CALENDAR_LOADED
        _cal._ALL_TRADING_DAYS.clear()
        _cal._ALL_TRADING_DAYS.update(self.ALL_TRADING)
        _cal._STATIC_HOLIDAYS.clear()
        _cal._CALENDAR_LOADED = True
        _cal.is_trading_day.cache_clear()

    def tearDown(self):
        _cal._ALL_TRADING_DAYS.clear()
        _cal._ALL_TRADING_DAYS.update(self._saved_trading)
        _cal._STATIC_HOLIDAYS.update(self._saved_holidays)
        _cal._CALENDAR_LOADED = self._saved_loaded
        _cal.is_trading_day.cache_clear()


# ---------------------------------------------------------------------------
# is_trading_day — fallback mode (weekend / weekday)
# ---------------------------------------------------------------------------

class TestIsTradingDayWeekends(_FallbackTestBase):
    """Saturdays and Sundays are never trading days."""

    def test_saturday_2024_01_06(self):
        self.assertFalse(_cal.is_trading_day("2024-01-06"))

    def test_sunday_2024_01_07(self):
        self.assertFalse(_cal.is_trading_day("2024-01-07"))

    def test_saturday_midyear(self):
        self.assertFalse(_cal.is_trading_day("2024-06-29"))

    def test_sunday_december(self):
        self.assertFalse(_cal.is_trading_day("2024-12-01"))


class TestIsTradingDayWeekdays(_FallbackTestBase):
    """Regular weekdays are trading days under fallback (no holiday data)."""

    def test_monday(self):
        self.assertTrue(_cal.is_trading_day("2024-01-08"))

    def test_tuesday(self):
        self.assertTrue(_cal.is_trading_day("2024-01-09"))

    def test_wednesday(self):
        self.assertTrue(_cal.is_trading_day("2024-01-03"))

    def test_thursday(self):
        self.assertTrue(_cal.is_trading_day("2024-01-04"))

    def test_friday(self):
        self.assertTrue(_cal.is_trading_day("2024-01-05"))


# ---------------------------------------------------------------------------
# is_trading_day — populated mode (holidays excluded from whitelist)
# ---------------------------------------------------------------------------

class TestIsTradingDayHolidays(_PopulatedTestBase):
    """Known A-share holidays must be non-trading.  These dates are NOT in
    the populated _ALL_TRADING_DAYS set, so the whitelist rejects them."""

    # -- New Year's Day (Jan 1, Monday) --
    def test_new_year_2024(self):
        self.assertFalse(_cal.is_trading_day("2024-01-01"))

    # -- Chinese New Year (Feb 9–17, 2024) --
    def test_cny_eve_feb9_friday(self):
        self.assertFalse(_cal.is_trading_day("2024-02-09"))

    def test_cny_feb10_saturday(self):
        self.assertFalse(_cal.is_trading_day("2024-02-10"))

    def test_cny_feb12_monday(self):
        self.assertFalse(_cal.is_trading_day("2024-02-12"))

    def test_cny_feb14_wednesday(self):
        self.assertFalse(_cal.is_trading_day("2024-02-14"))

    def test_cny_feb16_friday(self):
        self.assertFalse(_cal.is_trading_day("2024-02-16"))

    # -- Qingming (Apr 4–5, Thursday–Friday) --
    def test_qingming_apr4_thursday(self):
        self.assertFalse(_cal.is_trading_day("2024-04-04"))

    def test_qingming_apr5_friday(self):
        self.assertFalse(_cal.is_trading_day("2024-04-05"))

    # -- Labour Day (May 1–3, Wednesday–Friday) --
    def test_labour_day_may1_wednesday(self):
        self.assertFalse(_cal.is_trading_day("2024-05-01"))

    def test_labour_day_may2_thursday(self):
        self.assertFalse(_cal.is_trading_day("2024-05-02"))

    def test_labour_day_may3_friday(self):
        self.assertFalse(_cal.is_trading_day("2024-05-03"))

    # -- Dragon Boat Festival (Jun 10, Monday) --
    def test_dragon_boat_jun10_monday(self):
        self.assertFalse(_cal.is_trading_day("2024-06-10"))

    # -- Mid-Autumn Festival (Sep 16–17, Monday–Tuesday) --
    def test_mid_autumn_sep16_monday(self):
        self.assertFalse(_cal.is_trading_day("2024-09-16"))

    def test_mid_autumn_sep17_tuesday(self):
        self.assertFalse(_cal.is_trading_day("2024-09-17"))

    # -- National Day (Oct 1–7) --
    def test_national_day_oct1_tuesday(self):
        self.assertFalse(_cal.is_trading_day("2024-10-01"))

    def test_national_day_oct2_wednesday(self):
        self.assertFalse(_cal.is_trading_day("2024-10-02"))

    def test_national_day_oct3_thursday(self):
        self.assertFalse(_cal.is_trading_day("2024-10-03"))

    def test_national_day_oct4_friday(self):
        self.assertFalse(_cal.is_trading_day("2024-10-04"))

    def test_national_day_oct7_monday(self):
        self.assertFalse(_cal.is_trading_day("2024-10-07"))

    # -- CNY 2025 (Jan 28–31) --
    def test_cny_2025_jan28_tuesday(self):
        self.assertFalse(_cal.is_trading_day("2025-01-28"))

    def test_cny_2025_jan29_wednesday(self):
        self.assertFalse(_cal.is_trading_day("2025-01-29"))

    def test_cny_2025_jan31_friday(self):
        self.assertFalse(_cal.is_trading_day("2025-01-31"))


class TestIsTradingDayRegular(_PopulatedTestBase):
    """Regular trading days are in the whitelist and return True."""

    def test_first_trading_day_2024(self):
        self.assertTrue(_cal.is_trading_day("2024-01-02"))

    def test_day_before_cny(self):
        self.assertTrue(_cal.is_trading_day("2024-02-08"))

    def test_day_after_cny(self):
        self.assertTrue(_cal.is_trading_day("2024-02-19"))

    def test_day_before_national_day(self):
        self.assertTrue(_cal.is_trading_day("2024-09-30"))

    def test_day_after_national_day(self):
        self.assertTrue(_cal.is_trading_day("2024-10-08"))

    def test_leap_day(self):
        self.assertTrue(_cal.is_trading_day("2024-02-29"))


# ---------------------------------------------------------------------------
# next_trading_day — fallback mode (weekend skipping only)
# ---------------------------------------------------------------------------

class TestNextTradingDayForward(_FallbackTestBase):
    """next_trading_day(d, n) with n > 0 (forward)."""

    def test_friday_to_monday(self):
        """Skip Saturday + Sunday."""
        self.assertEqual(_cal.next_trading_day("2024-01-05", 1), "2024-01-08")

    def test_saturday_to_monday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-06", 1), "2024-01-08")

    def test_sunday_to_monday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-07", 1), "2024-01-08")

    def test_monday_to_tuesday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-08", 1), "2024-01-09")

    def test_thursday_to_friday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-04", 1), "2024-01-05")

    def test_friday_forward_two(self):
        """Fri + 2 = Tue (skip weekend)."""
        self.assertEqual(_cal.next_trading_day("2024-01-05", 2), "2024-01-09")

    def test_multiple_steps_monday(self):
        """Mon + 3 = Thu."""
        self.assertEqual(_cal.next_trading_day("2024-01-08", 3), "2024-01-11")

    def test_multiple_steps_friday(self):
        """Fri + 5 = Fri next week."""
        self.assertEqual(_cal.next_trading_day("2024-01-05", 5), "2024-01-12")

    def test_friday_forward_ten(self):
        """Fri + 10 = two full weeks later."""
        self.assertEqual(_cal.next_trading_day("2024-01-05", 10), "2024-01-19")

    def test_across_month_boundary(self):
        """Wed Jan 31 + 1 = Thu Feb 1 (no weekend between them)."""
        self.assertEqual(_cal.next_trading_day("2024-01-31", 1), "2024-02-01")


class TestNextTradingDayBackward(_FallbackTestBase):
    """next_trading_day(d, n) with n < 0 (backward)."""

    def test_monday_to_friday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-08", -1), "2024-01-05")

    def test_saturday_to_friday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-06", -1), "2024-01-05")

    def test_sunday_to_friday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-07", -1), "2024-01-05")

    def test_tuesday_to_monday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-09", -1), "2024-01-08")

    def test_friday_to_thursday(self):
        self.assertEqual(_cal.next_trading_day("2024-01-05", -1), "2024-01-04")

    def test_multiple_steps_friday(self):
        """Fri - 3 = Tue."""
        self.assertEqual(_cal.next_trading_day("2024-01-05", -3), "2024-01-02")

    def test_multiple_steps_wednesday(self):
        """Wed - 5 = Wed previous week."""
        self.assertEqual(_cal.next_trading_day("2024-01-10", -5), "2024-01-03")


# ---------------------------------------------------------------------------
# next_trading_day — populated mode (holiday-aware)
# ---------------------------------------------------------------------------

class TestNextTradingDayHolidayAware(_PopulatedTestBase):
    """next_trading_day must skip A-share holidays, not just weekends."""

    def test_forward_across_cny(self):
        """Feb 8 (Thu, last day before CNY) + 1 = Feb 19 (Mon)."""
        self.assertEqual(_cal.next_trading_day("2024-02-08", 1), "2024-02-19")

    def test_forward_across_cny_two_steps(self):
        """Feb 8 + 2 = Feb 20 (Tue)."""
        self.assertEqual(_cal.next_trading_day("2024-02-08", 2), "2024-02-20")

    def test_forward_across_cny_three_steps(self):
        """Feb 8 + 3 = Feb 21 (Wed)."""
        self.assertEqual(_cal.next_trading_day("2024-02-08", 3), "2024-02-21")

    def test_forward_across_national_day(self):
        """Sep 30 + 1 = Oct 8 (skip Oct 1–7)."""
        self.assertEqual(_cal.next_trading_day("2024-09-30", 1), "2024-10-08")

    def test_forward_across_national_day_five_steps(self):
        """Sep 30 + 5 = Oct 14 (Mon).  Trading days: Oct 8,9,10,11,14."""
        self.assertEqual(_cal.next_trading_day("2024-09-30", 5), "2024-10-14")

    def test_backward_across_cny(self):
        """Feb 19 (Mon, after CNY) - 1 = Feb 8 (Thu)."""
        self.assertEqual(_cal.next_trading_day("2024-02-19", -1), "2024-02-08")

    def test_backward_across_national_day(self):
        """Oct 8 (Tue) - 1 = Sep 30 (Mon)."""
        self.assertEqual(_cal.next_trading_day("2024-10-08", -1), "2024-09-30")

    def test_backward_across_qingming(self):
        """Apr 8 (Mon) - 1 = Apr 3 (Wed, skip Thu-Fri Qingming)."""
        self.assertEqual(_cal.next_trading_day("2024-04-08", -1), "2024-04-03")

    def test_forward_across_labour_day(self):
        """Apr 30 (Tue) + 1 = May 6 (Mon, skip May 1-3)."""
        self.assertEqual(_cal.next_trading_day("2024-04-30", 1), "2024-05-06")


# ---------------------------------------------------------------------------
# prev_trading_day — convenience wrapper
# ---------------------------------------------------------------------------

class TestPrevTradingDay(_FallbackTestBase):
    """prev_trading_day(d, n) ≡ next_trading_day(d, -n)."""

    def test_from_tuesday(self):
        self.assertEqual(_cal.prev_trading_day("2024-01-09", 1), "2024-01-08")

    def test_from_saturday(self):
        self.assertEqual(_cal.prev_trading_day("2024-01-06", 1), "2024-01-05")

    def test_from_sunday(self):
        self.assertEqual(_cal.prev_trading_day("2024-01-07", 1), "2024-01-05")

    def test_multiple_steps(self):
        """Fri prev 3 = Tue."""
        self.assertEqual(_cal.prev_trading_day("2024-01-05", 3), "2024-01-02")

    def test_multiple_steps_midweek(self):
        """Thu prev 5 = Thu previous week."""
        self.assertEqual(_cal.prev_trading_day("2024-01-11", 5), "2024-01-04")


class TestPrevTradingDayHolidayAware(_PopulatedTestBase):
    """prev_trading_day with holiday-populated data."""

    def test_after_cny(self):
        self.assertEqual(_cal.prev_trading_day("2024-02-19", 1), "2024-02-08")

    def test_after_national_day(self):
        self.assertEqual(_cal.prev_trading_day("2024-10-08", 1), "2024-09-30")


# ---------------------------------------------------------------------------
# trading_days_between
# ---------------------------------------------------------------------------

class TestTradingDaysBetween(_FallbackTestBase):
    """trading_days_between(start, end) — inclusive range."""

    def test_one_week(self):
        days = _cal.trading_days_between("2024-01-08", "2024-01-12")
        self.assertEqual(days, ["2024-01-08", "2024-01-09", "2024-01-10",
                                "2024-01-11", "2024-01-12"])

    def test_two_weeks(self):
        days = _cal.trading_days_between("2024-01-08", "2024-01-19")
        self.assertEqual(len(days), 10)

    def test_weekend_only_empty(self):
        days = _cal.trading_days_between("2024-01-06", "2024-01-07")
        self.assertEqual(days, [])

    def test_single_trading_day(self):
        days = _cal.trading_days_between("2024-01-03", "2024-01-03")
        self.assertEqual(days, ["2024-01-03"])

    def test_single_non_trading_day(self):
        days = _cal.trading_days_between("2024-01-06", "2024-01-06")
        self.assertEqual(days, [])

    def test_friday_to_monday_inclusive(self):
        """Fri to Mon: 2 trading days in fallback mode."""
        days = _cal.trading_days_between("2024-01-05", "2024-01-08")
        self.assertEqual(days, ["2024-01-05", "2024-01-08"])


class TestTradingDaysBetweenHolidayAware(_PopulatedTestBase):
    """trading_days_between must skip holidays in the populated set."""

    def test_across_national_day(self):
        days = _cal.trading_days_between("2024-09-27", "2024-10-11")
        self.assertEqual(days, ["2024-09-27", "2024-09-30",
                                "2024-10-08", "2024-10-09",
                                "2024-10-10", "2024-10-11"])

    def test_across_cny(self):
        days = _cal.trading_days_between("2024-02-08", "2024-02-20")
        self.assertEqual(days, ["2024-02-08", "2024-02-19", "2024-02-20"])

    def test_across_labour_day(self):
        days = _cal.trading_days_between("2024-04-30", "2024-05-07")
        self.assertEqual(days, ["2024-04-30", "2024-05-06", "2024-05-07"])


# ---------------------------------------------------------------------------
# next_rebalance_date — monthly (fallback mode: no holidays)
# ---------------------------------------------------------------------------

class TestNextRebalanceDateMonthlyFallback(_FallbackTestBase):
    """Monthly rebalance: last weekday of the next calendar month.
    No holidays → every weekday is a trading day, so result is simply
    the last weekday."""

    def test_jan_to_feb_leap_year(self):
        """Feb 2024 has 29 days; 29th is Thursday."""
        self.assertEqual(_cal.next_rebalance_date("2024-01-15", "monthly"),
                         "2024-02-29")

    def test_jan_to_feb_non_leap(self):
        """Feb 2023 has 28 days; 28th is Tuesday."""
        self.assertEqual(_cal.next_rebalance_date("2023-01-15", "monthly"),
                         "2023-02-28")

    def test_feb_to_mar_leap_year(self):
        """Mar 2024: 31st is Sunday, so last weekday is Fri 29th."""
        self.assertEqual(_cal.next_rebalance_date("2024-02-15", "monthly"),
                         "2024-03-29")

    def test_mar_to_apr(self):
        """Apr 2024: 30th is Tuesday."""
        self.assertEqual(_cal.next_rebalance_date("2024-03-15", "monthly"),
                         "2024-04-30")

    def test_apr_to_may(self):
        """May 2024: 31st is Friday."""
        self.assertEqual(_cal.next_rebalance_date("2024-04-15", "monthly"),
                         "2024-05-31")

    def test_may_to_jun(self):
        """Jun 2024: 30th is Sunday → last weekday Fri 28th."""
        self.assertEqual(_cal.next_rebalance_date("2024-05-15", "monthly"),
                         "2024-06-28")

    def test_jun_to_jul(self):
        """Jul 2024: 31st is Wednesday."""
        self.assertEqual(_cal.next_rebalance_date("2024-06-15", "monthly"),
                         "2024-07-31")

    def test_jul_to_aug(self):
        """Aug 2024: 31st is Saturday → last weekday Fri 30th."""
        self.assertEqual(_cal.next_rebalance_date("2024-07-15", "monthly"),
                         "2024-08-30")

    def test_aug_to_sep(self):
        """Sep 2024: 30th is Monday."""
        self.assertEqual(_cal.next_rebalance_date("2024-08-15", "monthly"),
                         "2024-09-30")

    def test_sep_to_oct(self):
        """Oct 2024: 31st is Thursday."""
        self.assertEqual(_cal.next_rebalance_date("2024-09-15", "monthly"),
                         "2024-10-31")

    def test_oct_to_nov(self):
        """Nov 2024: 30th is Saturday → last weekday Fri 29th."""
        self.assertEqual(_cal.next_rebalance_date("2024-10-15", "monthly"),
                         "2024-11-29")

    def test_nov_to_dec(self):
        """Dec 2024: 31st is Tuesday."""
        self.assertEqual(_cal.next_rebalance_date("2024-11-15", "monthly"),
                         "2024-12-31")

    def test_dec_year_rollover(self):
        """Jan 2025: 31st is Friday."""
        self.assertEqual(_cal.next_rebalance_date("2024-12-15", "monthly"),
                         "2025-01-31")

    def test_from_end_of_month(self):
        """From Jan 31 to last weekday of Feb."""
        self.assertEqual(_cal.next_rebalance_date("2024-01-31", "monthly"),
                         "2024-02-29")

    def test_from_last_day_march(self):
        """From Mar 31 to last weekday of Apr."""
        self.assertEqual(_cal.next_rebalance_date("2024-03-31", "monthly"),
                         "2024-04-30")


# ---------------------------------------------------------------------------
# next_rebalance_date — monthly (populated mode: holidays affect last day)
# ---------------------------------------------------------------------------

class TestNextRebalanceDateMonthlyPopulated(_PopulatedTestBase):
    """Monthly rebalance with real holiday data: last trading day may be
    earlier than the last weekday due to holidays."""

    def test_dec_2024_rollover(self):
        """Jan 2025 last trading day is the 27th (CNY closes Jan 28-31).
        Under fallback this would be Jan 31."""
        self.assertEqual(_cal.next_rebalance_date("2024-12-15", "monthly"),
                         "2025-01-27")

    def test_from_end_of_dec_2024(self):
        self.assertEqual(_cal.next_rebalance_date("2024-12-31", "monthly"),
                         "2025-01-27")


# ---------------------------------------------------------------------------
# next_rebalance_date — quarterly
# ---------------------------------------------------------------------------

class TestNextRebalanceDateQuarterlyFallback(_FallbackTestBase):
    """Quarterly rebalance: last weekday of the first month of the next
    calendar quarter.  No holidays → last weekday = last trading day."""

    def test_q1_to_q2_jan(self):
        """Apr 2024: 30th is Tuesday."""
        self.assertEqual(_cal.next_rebalance_date("2024-01-15", "quarterly"),
                         "2024-04-30")

    def test_q1_to_q2_feb(self):
        self.assertEqual(_cal.next_rebalance_date("2024-02-15", "quarterly"),
                         "2024-04-30")

    def test_q1_to_q2_mar(self):
        self.assertEqual(_cal.next_rebalance_date("2024-03-15", "quarterly"),
                         "2024-04-30")

    def test_q2_to_q3_apr(self):
        """Jul 2024: 31st is Wednesday."""
        self.assertEqual(_cal.next_rebalance_date("2024-04-15", "quarterly"),
                         "2024-07-31")

    def test_q2_to_q3_may(self):
        self.assertEqual(_cal.next_rebalance_date("2024-05-15", "quarterly"),
                         "2024-07-31")

    def test_q2_to_q3_jun(self):
        self.assertEqual(_cal.next_rebalance_date("2024-06-15", "quarterly"),
                         "2024-07-31")

    def test_q3_to_q4_jul(self):
        """Oct 2024: 31st is Thursday."""
        self.assertEqual(_cal.next_rebalance_date("2024-07-15", "quarterly"),
                         "2024-10-31")

    def test_q3_to_q4_aug(self):
        self.assertEqual(_cal.next_rebalance_date("2024-08-15", "quarterly"),
                         "2024-10-31")

    def test_q3_to_q4_sep(self):
        self.assertEqual(_cal.next_rebalance_date("2024-09-15", "quarterly"),
                         "2024-10-31")

    def test_q4_to_q1_next_year_oct(self):
        """Jan 2025: 31st is Friday."""
        result = _cal.next_rebalance_date("2024-10-15", "quarterly")
        self.assertEqual(result, "2025-01-31")

    def test_q4_to_q1_next_year_nov(self):
        result = _cal.next_rebalance_date("2024-11-15", "quarterly")
        self.assertEqual(result, "2025-01-31")

    def test_q4_to_q1_next_year_dec(self):
        result = _cal.next_rebalance_date("2024-12-15", "quarterly")
        self.assertEqual(result, "2025-01-31")

    def test_from_last_day_of_quarter(self):
        """Mar 31 → next quarter first month is April."""
        self.assertEqual(_cal.next_rebalance_date("2024-03-31", "quarterly"),
                         "2024-04-30")

    def test_from_first_day_of_quarter(self):
        """Apr 1 → next quarter first month is July."""
        self.assertEqual(_cal.next_rebalance_date("2024-04-01", "quarterly"),
                         "2024-07-31")


class TestNextRebalanceDateQuarterlyPopulated(_PopulatedTestBase):
    """Quarterly rebalance with holiday data."""

    def test_q4_rollover_with_cny_impact(self):
        """Jan 2025 last trading day is the 27th (CNY)."""
        result = _cal.next_rebalance_date("2024-11-15", "quarterly")
        self.assertEqual(result, "2025-01-27")

    def test_q4_rollover_dec(self):
        result = _cal.next_rebalance_date("2024-12-20", "quarterly")
        self.assertEqual(result, "2025-01-27")


if __name__ == "__main__":
    unittest.main()
