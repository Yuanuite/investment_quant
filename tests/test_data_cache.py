"""Unit tests for sop.data_cache.DataCache -- memory preload cache."""
from __future__ import annotations

import time
import unittest

from sop.data_cache import DataCache
from sop.schemas import Bar


class TestDataCache(unittest.TestCase):
    """{date: {code: Bar}} O(1) lookup with preload."""

    def setUp(self):
        self.cache = DataCache()
        # 2 codes x 5 days of mock Bar objects
        self.bars = {
            "sh.600000": [
                Bar(symbol="sh.600000", timestamp="2024-01-03T09:30:00",
                    open=10.0, high=10.5, low=9.8, close=10.2, volume=1_000_000.0),
                Bar(symbol="sh.600000", timestamp="2024-01-04T09:30:00",
                    open=10.3, high=10.7, low=10.1, close=10.5, volume=900_000.0),
                Bar(symbol="sh.600000", timestamp="2024-01-05T09:30:00",
                    open=10.5, high=10.9, low=10.3, close=10.8, volume=1_100_000.0),
                Bar(symbol="sh.600000", timestamp="2024-01-08T09:30:00",
                    open=10.8, high=11.2, low=10.6, close=11.0, volume=950_000.0),
                Bar(symbol="sh.600000", timestamp="2024-01-09T09:30:00",
                    open=11.0, high=11.5, low=10.9, close=11.3, volume=1_200_000.0),
            ],
            "sz.000001": [
                Bar(symbol="sz.000001", timestamp="2024-01-03T09:30:00",
                    open=15.0, high=15.8, low=14.5, close=15.2, volume=500_000.0),
                Bar(symbol="sz.000001", timestamp="2024-01-04T09:30:00",
                    open=15.2, high=15.9, low=15.0, close=15.6, volume=480_000.0),
                Bar(symbol="sz.000001", timestamp="2024-01-05T09:30:00",
                    open=15.6, high=16.2, low=15.3, close=16.0, volume=520_000.0),
                Bar(symbol="sz.000001", timestamp="2024-01-08T09:30:00",
                    open=16.0, high=16.5, low=15.8, close=16.3, volume=490_000.0),
                Bar(symbol="sz.000001", timestamp="2024-01-09T09:30:00",
                    open=16.3, high=16.8, low=16.0, close=16.6, volume=550_000.0),
            ],
        }
        self.cache.preload(self.bars)

    # -- preload --------------------------------------------------------------

    def test_preload_builds_index(self):
        """Preload builds {date: {code: Bar}} index, codes set, and sorted dates."""
        daily = self.cache._daily
        # 5 unique dates
        self.assertEqual(len(daily), 5)
        # Each date has exactly 2 codes
        for d in daily:
            self.assertEqual(len(daily[d]), 2, f"date {d} should have 2 codes")
        # codes set
        self.assertEqual(self.cache._codes, {"sh.600000", "sz.000001"})
        # dates sorted
        self.assertEqual(self.cache._dates,
                         ["2024-01-03", "2024-01-04", "2024-01-05",
                          "2024-01-08", "2024-01-09"])

    def test_preload_accepts_dict_bars(self):
        """Preload also accepts raw dicts and converts them to Bar objects."""
        fresh = DataCache()
        dict_input = {
            "sh.600000": [
                {"symbol": "sh.600000", "timestamp": "2024-06-03T09:30:00",
                 "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 100.0},
            ],
        }
        fresh.preload(dict_input)
        bar = fresh.get("sh.600000", "2024-06-03")
        self.assertIsInstance(bar, Bar)
        self.assertEqual(bar.close, 1.5)

    # -- get ------------------------------------------------------------------

    def test_get_returns_correct_bar(self):
        """get returns the correct Bar for a valid code and date."""
        bar = self.cache.get("sh.600000", "2024-01-05")
        self.assertIsNotNone(bar)
        self.assertEqual(bar.symbol, "sh.600000")
        self.assertEqual(bar.close, 10.8)

        bar = self.cache.get("sz.000001", "2024-01-09")
        self.assertIsNotNone(bar)
        self.assertEqual(bar.symbol, "sz.000001")
        self.assertEqual(bar.close, 16.6)

    def test_get_missing_code_returns_none(self):
        """get returns None for a code not in the cache."""
        self.assertIsNone(self.cache.get("zz.999999", "2024-01-05"))

    def test_get_missing_date_returns_none(self):
        """get returns None for a date not in the cache."""
        self.assertIsNone(self.cache.get("sh.600000", "2023-01-01"))

    def test_get_missing_both_returns_none(self):
        """get returns None when both code and date are missing."""
        self.assertIsNone(self.cache.get("zz.999999", "2023-01-01"))

    # -- history --------------------------------------------------------------

    def test_history_returns_correct_window(self):
        """history returns bar_count days ending on date (inclusive)."""
        result = self.cache.history(["sh.600000"], "2024-01-08", bar_count=3)
        rows = result["sh.600000"]
        # 3 days: 2024-01-04, 2024-01-05, 2024-01-08 (note: 01-06 and 01-07 are weekend, skipped)
        # Wait -- dates are what was preloaded, not calendar contiguous.
        # Sorted dates: 01-03, 01-04, 01-05, 01-08, 01-09
        # So bar_count=3 ending at 01-08 => dates[2:4+1] = 01-05, 01-08
        # Actually: len=5, index of 01-08 = 3. start = max(0, 3-3+1) = 1
        # window = dates[1:4] = 01-04, 01-05, 01-08 => 3 rows
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["timestamp"][:10] for r in rows],
                         ["2024-01-04", "2024-01-05", "2024-01-08"])
        self.assertEqual(rows[-1]["close"], 11.0)  # 01-08 close

    def test_history_returns_subset_when_near_start(self):
        """history returns fewer days when near the start of available data."""
        result = self.cache.history(["sh.600000"], "2024-01-03", bar_count=10)
        rows = result["sh.600000"]
        # Only 1 day exists at or before 2024-01-03
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["close"], 10.2)

    def test_history_prevents_lookahead(self):
        """history must not return data after the requested date."""
        result = self.cache.history(["sh.600000"], "2024-01-05", bar_count=5)
        rows = result["sh.600000"]
        dates_in_result = [r["timestamp"][:10] for r in rows]
        self.assertNotIn("2024-01-08", dates_in_result)
        self.assertNotIn("2024-01-09", dates_in_result)
        # Should only contain dates <= 2024-01-05: 01-03, 01-04, 01-05
        self.assertEqual(dates_in_result,
                         ["2024-01-03", "2024-01-04", "2024-01-05"])

    def test_history_empty_codes_returns_empty(self):
        """history with empty code list returns an empty dict."""
        result = self.cache.history([], "2024-01-08", bar_count=3)
        self.assertEqual(result, {})

    def test_history_missing_date_returns_empty_for_each_code(self):
        """history with a missing date returns empty lists for each code."""
        result = self.cache.history(["sh.600000", "sz.000001"], "2099-01-01", bar_count=5)
        self.assertEqual(result, {"sh.600000": [], "sz.000001": []})

    def test_history_subset_fields(self):
        """history respects the fields parameter."""
        result = self.cache.history(["sh.600000"], "2024-01-05", bar_count=2,
                                    fields=["close", "volume"])
        rows = result["sh.600000"]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(set(row.keys()), {"close", "volume"})

    def test_history_multiple_codes(self):
        """history returns data for multiple codes simultaneously."""
        result = self.cache.history(["sh.600000", "sz.000001"], "2024-01-05", bar_count=2)
        self.assertEqual(len(result["sh.600000"]), 2)
        self.assertEqual(len(result["sz.000001"]), 2)
        self.assertEqual(result["sh.600000"][-1]["close"], 10.8)
        self.assertEqual(result["sz.000001"][-1]["close"], 16.0)

    # -- get_dates ------------------------------------------------------------

    def test_get_dates_returns_sorted(self):
        """get_dates returns a sorted list of all dates."""
        dates = self.cache.get_dates()
        self.assertEqual(dates,
                         ["2024-01-03", "2024-01-04", "2024-01-05",
                          "2024-01-08", "2024-01-09"])
        self.assertEqual(dates, sorted(dates))

    def test_get_dates_returns_copy(self):
        """get_dates returns a copy, not the internal list."""
        dates = self.cache.get_dates()
        dates.append("2024-01-10")
        self.assertEqual(len(self.cache._dates), 5)  # unchanged

    # -- get_codes ------------------------------------------------------------

    def test_get_codes_returns_all(self):
        """get_codes returns the set of all codes."""
        codes = self.cache.get_codes()
        self.assertEqual(codes, {"sh.600000", "sz.000001"})

    def test_get_codes_returns_copy(self):
        """get_codes returns a copy, not the internal set."""
        codes = self.cache.get_codes()
        codes.add("zz.999999")
        self.assertNotIn("zz.999999", self.cache._codes)

    # -- empty cache ----------------------------------------------------------

    def test_empty_cache_get_returns_none(self):
        """An empty cache returns None for any get call."""
        empty = DataCache()
        self.assertIsNone(empty.get("sh.600000", "2024-01-03"))

    def test_empty_cache_history_returns_empty(self):
        """An empty cache returns empty list for any history call."""
        empty = DataCache()
        result = empty.history(["sh.600000"], "2024-01-03", bar_count=5)
        self.assertEqual(result, {"sh.600000": []})

    def test_empty_cache_dates(self):
        """An empty cache returns an empty list from get_dates."""
        empty = DataCache()
        self.assertEqual(empty.get_dates(), [])

    def test_empty_cache_codes(self):
        """An empty cache returns an empty set from get_codes."""
        empty = DataCache()
        self.assertEqual(empty.get_codes(), set())

    # -- large dataset --------------------------------------------------------

    def test_large_dataset_performance(self):
        """100 stocks x 500 days preloads and queries quickly."""
        codes = [f"stock.{i:04d}" for i in range(100)]
        dates = [f"2024-{d//28+1:02d}-{(d%28)+1:02d}" for d in range(500)]
        huge = DataCache()
        bars_by_code: dict[str, list[Bar]] = {}
        for code in codes:
            bars_by_code[code] = [
                Bar(symbol=code, timestamp=f"{d}T09:30:00",
                    open=10.0, high=11.0, low=9.0, close=10.5, volume=1_000_000.0)
                for d in dates
            ]

        t0 = time.perf_counter()
        huge.preload(bars_by_code)
        preload_time = time.perf_counter() - t0

        # verify structure
        self.assertEqual(len(huge._dates), 500)
        self.assertEqual(len(huge._codes), 100)
        # spot-check a deep bar
        bar = huge.get("stock.0042", "2024-06-15")
        self.assertIsNotNone(bar)
        self.assertEqual(bar.symbol, "stock.0042")

        # query a broad history
        t1 = time.perf_counter()
        result = huge.history(codes[:50], "2024-12-28", bar_count=60)
        query_time = time.perf_counter() - t1
        self.assertEqual(len(result), 50)
        # each code should have up to 60 rows
        for code in codes[:50]:
            self.assertGreater(len(result[code]), 0)
            self.assertLessEqual(len(result[code]), 60)

        # Perf assertions: generous bounds for CI/dev machines
        self.assertLess(preload_time, 5.0, "preload > 5s — too slow")
        self.assertLess(query_time, 2.0, "history query > 2s — too slow")


if __name__ == "__main__":
    unittest.main()
