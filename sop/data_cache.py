"""{date: {code: Bar}} O(1) lookup with preload."""
from __future__ import annotations
from dataclasses import fields as dataclass_fields
from typing import Any
from sop.schemas import Bar


class DataCache:
    """{date: {code: Bar}} O(1) lookup with preload."""

    def __init__(self):
        self._daily: dict[str, dict[str, Bar]] = {}
        self._codes: set[str] = set()
        self._dates: list[str] = []

    def preload(self, bars_by_code: dict[str, list]) -> None:
        """Preload all bars into {date: {code: Bar}} for O(1) access.

        bars_by_code: {code: [Bar dicts or Bar objects]}
        Dict input handled (converted to Bar) so raw JSONL rows work directly.
        """
        daily: dict[str, dict[str, Bar]] = {}
        codes: set[str] = set()
        for code, bars in bars_by_code.items():
            codes.add(code)
            for bar in bars:
                if isinstance(bar, dict):
                    bar = Bar(**bar)
                daily.setdefault(bar.timestamp[:10], {})[code] = bar
        self._daily = daily
        self._codes = codes
        self._dates = sorted(daily)

    def get(self, code: str, date: str) -> Bar | None:
        """O(1) single bar lookup."""
        return self._daily.get(date, {}).get(code)

    def history(self, codes: list[str], date: str, bar_count: int, fields: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
        """Returns {code: [{field: value}, ...]} for bar_count days ending on date (inclusive).

        Prevents lookahead: data only up to 'date'.
        Returns fewer days if date is near the start of available data.
        """
        try:
            end = self._dates.index(date)
        except ValueError:
            return {code: [] for code in codes}

        start = max(0, end - bar_count + 1)
        window = self._dates[start:end + 1]

        if fields is None:
            fields = [f.name for f in dataclass_fields(Bar)]

        result: dict[str, list[dict[str, Any]]] = {}
        for code in codes:
            rows = []
            for d in window:
                bar = self._daily.get(d, {}).get(code)
                if bar is not None:
                    rows.append({f: getattr(bar, f) for f in fields})
            result[code] = rows
        return result

    def get_dates(self) -> list[str]:
        """Sorted list of all available dates."""
        return list(self._dates)

    def get_codes(self) -> set[str]:
        """All available codes."""
        return set(self._codes)
