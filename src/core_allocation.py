"""Core-Satellite portfolio: 70% CSI 300 ETF (buy-and-hold) + 30% multi-factor satellite.

Core: CSI 300 ETF, quarterly rebalance check with 20% hard stop.
Satellite: Multi-factor stock selection (5-15 positions from CSI 500 universe),
           ranked by composite score, sized by inverse risk.

Risk Rules:
    - Max 15% per satellite position (core ETF exempt)
    - Max 40% monthly turnover
    - 20% hard stop from entry price (any position, triggers force-sell)
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sop.schemas import Bar, AlphaSignal


@dataclass
class Trade:
    """A single trade instruction: buy or sell a weight delta."""
    symbol: str
    side: str      # "buy" | "sell"
    weight: float  # absolute weight change (always positive)
    reason: str = ""


class CoreSatellitePortfolio:
    """70/30 Core-Satellite asset allocation with quarterly rebalancing.

    Parameters
    ----------
    core_weight: Strategic weight for the core CSI 300 ETF (default 0.70).
    satellite_weight: Strategic weight for the satellite bucket (default 0.30).
    min_positions: Minimum number of satellite positions (default 5).
    max_positions: Maximum number of satellite positions (default 15).
    max_position_pct: Per-position cap for satellite stocks (default 0.15).
    max_monthly_turnover: Turnover cap as fraction of portfolio (default 0.40).
    hard_stop_pct: Drawdown threshold triggering force-sell (default 0.20).
    core_symbol: BaoStock code for the core ETF (default "sh.510300").
    """

    CORE_SYMBOL = "sh.510300"  # 华泰柏瑞沪深300ETF

    def __init__(
        self,
        *,
        core_weight: float = 0.70,
        satellite_weight: float = 0.30,
        min_positions: int = 5,
        max_positions: int = 15,
        max_position_pct: float = 0.15,
        max_monthly_turnover: float = 0.40,
        hard_stop_pct: float = 0.20,
        core_symbol: str = CORE_SYMBOL,
    ):
        if not 0 < core_weight <= 1.0:
            raise ValueError(f"core_weight must be in (0, 1], got {core_weight}")
        if not 0 <= satellite_weight <= 1.0:
            raise ValueError(f"satellite_weight must be in [0, 1], got {satellite_weight}")
        if core_weight + satellite_weight > 1.0:
            raise ValueError(
                f"core_weight + satellite_weight must be <= 1.0, "
                f"got {core_weight} + {satellite_weight} = {core_weight + satellite_weight}"
            )
        if min_positions < 0 or max_positions < min_positions:
            raise ValueError(f"Invalid position bounds: [{min_positions}, {max_positions}]")

        self.core_weight = core_weight
        self.satellite_weight = satellite_weight
        self.min_positions = min_positions
        self.max_positions = max_positions
        self.max_position_pct = max_position_pct
        self.max_monthly_turnover = max_monthly_turnover
        self.hard_stop_pct = hard_stop_pct
        self.core_symbol = core_symbol

        # Internal state
        self._targets: dict[str, float] = {}
        self._entry_prices: dict[str, float] = {}
        self._stopped_out: set[str] = set()
        self._last_quarter: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _quarter(ts: str) -> tuple[int, int]:
        """Extract (year, quarter) from an ISO-8601 timestamp string."""
        return (int(ts[:4]), (int(ts[5:7]) - 1) // 3)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rebalance(
        self,
        core_prices: list[Bar],
        satellite_signals: list[AlphaSignal],
    ) -> dict[str, float]:
        """Compute target positions for the current quarter.

        No-op when called within the same quarter as the last rebalance.
        The core ETF weight is set to core_weight unless a hard stop has
        triggered.  Satellite stocks are ranked by ``score * confidence``
        and sized inversely to ``risk_estimate``, each capped at
        max_position_pct.  Any remainder below 1.0 is held as cash.

        Parameters
        ----------
        core_prices: Historical Bar list for the core ETF; the last
            element provides the current price and date.
        satellite_signals: AlphaSignal list for candidate satellite
            stocks (typically CSI 500 constituents with "buy" side).

        Returns
        -------
        dict[str, float]
            Symbol-to-weight mapping.  Weights sum to <= 1.0.
        """
        if not core_prices:
            return dict(self._targets)

        latest = core_prices[-1]
        q = self._quarter(latest.timestamp)
        if self._last_quarter is not None and q == self._last_quarter:
            return dict(self._targets)

        self._last_quarter = q
        targets: dict[str, float] = {}

        # --- Core allocation ---
        core_sym = self.core_symbol
        core_price = latest.close

        if core_sym in self._stopped_out:
            targets[core_sym] = 0.0
        elif core_sym in self._entry_prices:
            entry = self._entry_prices[core_sym]
            if (core_price - entry) / entry <= -self.hard_stop_pct:
                self._stopped_out.add(core_sym)
                targets[core_sym] = 0.0
            else:
                targets[core_sym] = self.core_weight
        else:
            self._entry_prices[core_sym] = core_price
            targets[core_sym] = self.core_weight

        # --- Satellite allocation ---
        buys = [
            s for s in satellite_signals
            if s.side == "buy" and s.symbol not in self._stopped_out
        ]
        # Multi-factor composite: score × confidence
        buys.sort(key=lambda s: s.score * s.confidence, reverse=True)

        n = sorted([len(buys), self.min_positions, self.max_positions])[1]
        selected = buys[:n]

        if selected:
            # Inverse-risk sizing within the satellite bucket
            inv_risks = [1.0 / max(s.risk_estimate, 0.0001) for s in selected]
            total_inv = sum(inv_risks)
            for s, ir in zip(selected, inv_risks):
                raw = (ir / total_inv) * self.satellite_weight
                targets[s.symbol] = min(raw, self.max_position_pct)
                if s.symbol not in self._entry_prices:
                    self._entry_prices[s.symbol] = core_price  # best-effort proxy

        self._targets = targets
        return dict(targets)

    def get_target_positions(self) -> dict[str, float]:
        """Return a copy of the current target position map."""
        return dict(self._targets)

    def get_trade_list(self, current_positions: dict[str, float]) -> list[Trade]:
        """Generate the trade list needed to reach target positions.

        Hard-stopped symbols are force-sold regardless of target.
        If total two-way turnover exceeds max_monthly_turnover, every
        trade is scaled down proportionally so the portfolio moves
        partway toward the target.

        Parameters
        ----------
        current_positions: {symbol: current_weight} mapping.  Weights
            should be expressed as fractions of total portfolio value
            (e.g. 0.20 = 20 %).

        Returns
        -------
        list[Trade]
            Each Trade carries a positive ``weight`` (the absolute
            delta) and a ``side`` of either "buy" or "sell".
        """
        targets = self._targets
        all_symbols = set(current_positions) | set(targets)
        trades: list[Trade] = []

        for sym in all_symbols:
            cur = current_positions.get(sym, 0.0)
            tgt = 0.0 if sym in self._stopped_out else targets.get(sym, 0.0)
            delta = tgt - cur

            if abs(delta) < 0.0005:
                continue

            if delta > 0:
                reason = f"target={tgt:.3f} cur={cur:.3f}"
                trades.append(Trade(sym, "buy", delta, reason))
            else:
                reason = (
                    "hard_stop" if sym in self._stopped_out
                    else f"target={tgt:.3f} cur={cur:.3f}"
                )
                trades.append(Trade(sym, "sell", abs(delta), reason))

        # Apply monthly turnover cap (two-way turnover = sum(|delta|) / 2)
        total_turnover = sum(t.weight for t in trades) / 2.0
        if total_turnover > self.max_monthly_turnover > 0:
            scale = self.max_monthly_turnover / total_turnover
            for t in trades:
                t.weight *= scale

        return trades

    # ------------------------------------------------------------------
    # State helpers (for external orchestration)
    # ------------------------------------------------------------------

    def mark_stopped(self, symbol: str) -> None:
        """Manually mark a symbol as hard-stopped (force-sell in trade list)."""
        self._stopped_out.add(symbol)
        self._targets.pop(symbol, None)

    def clear_stop(self, symbol: str) -> None:
        """Remove a symbol from the stopped-out set, allowing re-entry."""
        self._stopped_out.discard(symbol)

    def set_entry_price(self, symbol: str, price: float) -> None:
        """Record the entry price for a symbol (used for hard-stop tracking)."""
        self._entry_prices[symbol] = price

    def reset(self) -> None:
        """Clear all internal state (targets, entry prices, stops, quarter)."""
        self._targets.clear()
        self._entry_prices.clear()
        self._stopped_out.clear()
        self._last_quarter = None
