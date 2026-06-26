"""Dividend processing for backtesting — matches xxybacktest's F-series logic.

Dividend lifecycle in the A-share market:
  1. 股权登记日 (register_date): must hold stock on this date to receive dividend.
  2. 除权除息日 (ex_date):       stock trades ex-dividend; stock dividends are credited.
  3. 派息日 (pay_date):          cash dividend is actually paid.

Usage::

    from sop.dividend import load_dividends, DividendProcessor

    data = load_dividends("dividends.jsonl")
    proc = DividendProcessor(data)
    result = proc.process_before_market("2024-06-25", positions)
    cash, records = proc.process_after_market("2024-07-10", positions, cash)
"""
from __future__ import annotations
import json

from sop.schemas import DividendInfo


class DividendProcessor:
    """Process dividends in an event-driven backtest.

    Three key dates per dividend:

    * register_date — after market close, the dividend is "captured": the
      current share count is recorded so the correct cash amount is paid
      later even if the position changes.
    * ex_date — before market opens, stock dividend shares are credited to
      the position and total cost basis is unchanged (per-share cost falls).
    * pay_date — after market close, cash dividend is added to the account
      and total cost basis is reduced by the cash amount (return of capital).

    Parameters
    ----------
    dividend_data:
        {code: [DividendInfo, ...]} — each list should be sorted by ex_date
        for correct iteration.
    """

    def __init__(self, dividend_data: dict[str, list[DividendInfo]]) -> None:
        self._data = dividend_data
        # {(code, register_date, pay_date): shares_captured}
        # Retains the share count at register_date so pay_date uses the
        # correct denominator regardless of intermediate trading.
        self._pending: dict[tuple[str, str, str], float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_before_market(
        self, date: str, positions: dict[str, dict],
    ) -> dict[str, dict]:
        """Process stock dividends on *ex_date* before the market opens.

        For each held position whose *ex_date* matches *date*:

        * Increase shares by ``stk_div * current shares``.
        * Total *cost_basis* stays the same (per-share cost decreases).

        Parameters
        ----------
        date:
            Current trading date (YYYY-MM-DD).
        positions:
            {code: {"shares": float, "cost_basis": float, ...}}.

        Returns
        -------
        {code: {"added_shares": float, "new_cost_basis": float}}
        """
        result: dict[str, dict] = {}
        for code, pos in positions.items():
            shares = pos.get("shares", 0.0)
            if shares <= 0:
                continue
            for div in self._data.get(code, []):
                if div.ex_date != date:
                    continue
                added = shares * div.stk_div
                if added > 0:
                    pos["shares"] = shares + added
                cost_basis = pos.get("cost_basis", 0.0)
                # Total cost basis unchanged — only shares increased.
                result[code] = {"added_shares": added, "new_cost_basis": cost_basis}
                break  # at most one dividend per code per date
        return result

    def process_after_market(
        self, date: str, positions: dict[str, dict], cash: float,
    ) -> tuple[float, list[dict]]:
        """Process dividends after market close.

        On *register_date* — capture the dividend and the current share
        count so the correct cash amount is paid even if the position
        changes before *pay_date*.

        On *pay_date* — add cash dividend to the account and reduce total
        *cost_basis* by the cash amount (return of capital).

        Parameters
        ----------
        date:
            Current trading date (YYYY-MM-DD).
        positions:
            {code: {"shares": float, "cost_basis": float, ...}}.
        cash:
            Current cash balance.

        Returns
        -------
        (new_cash, [dividend_record_dict, ...])
        """
        records: list[dict] = []

        # -- Phase 1: capture on register_date --------------------------
        for code, pos in positions.items():
            shares = pos.get("shares", 0.0)
            if shares <= 0:
                continue
            for div in self._data.get(code, []):
                if div.register_date != date:
                    continue
                key = (code, div.register_date, div.pay_date)
                if key not in self._pending:
                    self._pending[key] = shares
                records.append({
                    "action": "captured",
                    "code": code,
                    "ex_date": div.ex_date,
                    "register_date": div.register_date,
                    "pay_date": div.pay_date,
                    "cash_div": div.cash_div,
                    "stk_div": div.stk_div,
                    "shares_on_register": shares,
                })

        # -- Phase 2: distribute on pay_date ----------------------------
        for (code, reg_date, pay_date), reg_shares in list(self._pending.items()):
            if pay_date != date:
                continue
            # Find the DividendInfo to get cash_div
            div = self._find_dividend(code, reg_date, pay_date)
            if div is None or div.cash_div <= 0:
                del self._pending[(code, reg_date, pay_date)]
                continue

            cash_dividend = reg_shares * div.cash_div
            cash += cash_dividend

            # Reduce total cost_basis by the cash dividend (return of capital)
            if code in positions:
                cb = positions[code].get("cost_basis", 0.0)
                positions[code]["cost_basis"] = max(0.0, cb - cash_dividend)

            records.append({
                "action": "paid",
                "code": code,
                "ex_date": div.ex_date,
                "register_date": reg_date,
                "pay_date": pay_date,
                "cash_div": div.cash_div,
                "stk_div": div.stk_div,
                "shares_on_register": reg_shares,
                "cash_received": cash_dividend,
            })
            del self._pending[(code, reg_date, pay_date)]

        return cash, records

    def get_upcoming(self, date: str) -> list[DividendInfo]:
        """Return dividends whose register_date ≤ *date* < pay_date.

        These are dividends already locked in (registration passed) but not
        yet paid out — useful for cash planning.
        """
        result: list[DividendInfo] = []
        for dividends in self._data.values():
            for div in dividends:
                if div.register_date <= date < div.pay_date:
                    result.append(div)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_dividend(
        self, code: str, register_date: str, pay_date: str,
    ) -> DividendInfo | None:
        """Return the DividendInfo matching the given code and dates."""
        for div in self._data.get(code, []):
            if div.register_date == register_date and div.pay_date == pay_date:
                return div
        return None


# ------------------------------------------------------------------
# Loader
# ------------------------------------------------------------------

def load_dividends(jsonl_path: str) -> dict[str, list[DividendInfo]]:
    """Load DividendInfo records from a JSONL file.

    Each line must be a JSON object with at least the keys ``code``,
    ``ex_date``, ``register_date``, and ``pay_date``.

    Returns ``{code: [DividendInfo, ...]``} — records are kept in file order
    (callers should sort by ex_date if needed).
    """
    result: dict[str, list[DividendInfo]] = {}
    with open(jsonl_path) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            div = DividendInfo(**data)
            result.setdefault(div.code, []).append(div)
    return result
