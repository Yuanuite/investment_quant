"""Commission and slippage calculation correctness tests.

Tests: OrderCost, calc_commission, calc_slippage, apply_cost.
Covers buy/sell branches, minimum commission floor, fixed and price-related slippage,
and a full roundtrip with net cash flows.
"""
from __future__ import annotations

import unittest

from sop.commission import (
    FixedSlippage,
    OrderCost,
    PriceRelatedSlippage,
    apply_cost,
    calc_commission,
    calc_slippage,
)


# ---------------------------------------------------------------------------
# OrderCost
# ---------------------------------------------------------------------------
class TestOrderCost(unittest.TestCase):
    """Dataclass default and custom construction."""

    def test_default_values(self):
        c = OrderCost()
        self.assertEqual(c.open_commission, 0.0003)
        self.assertEqual(c.close_commission, 0.0003)
        self.assertEqual(c.open_tax, 0.0)
        self.assertEqual(c.close_tax, 0.001)
        self.assertEqual(c.min_commission, 5.0)

    def test_custom_values(self):
        c = OrderCost(
            open_commission=0.0005,
            close_commission=0.0002,
            open_tax=0.0005,
            close_tax=0.0005,
            min_commission=1.0,
        )
        self.assertEqual(c.open_commission, 0.0005)
        self.assertEqual(c.close_commission, 0.0002)
        self.assertEqual(c.open_tax, 0.0005)
        self.assertEqual(c.close_tax, 0.0005)
        self.assertEqual(c.min_commission, 1.0)


# ---------------------------------------------------------------------------
# calc_commission
# ---------------------------------------------------------------------------
class TestCalcCommission(unittest.TestCase):
    """calc_commission(value, rate, tax_rate, min_comm)."""

    def test_buy_commission_no_tax(self):
        """Buy has no tax (open_tax = 0). Only commission applies."""
        # value * rate = 10000 * 0.0003 = 3.0 < min_comm 5.0
        result = calc_commission(10000.0, 0.0003, 0.0, 5.0)
        self.assertAlmostEqual(result, 5.0)

    def test_sell_commission_tax_and_commission(self):
        """Sell has both stamp tax and commission."""
        # max(10000 * 0.0003, 5.0) + 10000 * 0.001 = 5.0 + 10.0 = 15.0
        result = calc_commission(10000.0, 0.0003, 0.001, 5.0)
        self.assertAlmostEqual(result, 15.0)

    def test_min_commission_applied(self):
        """Small order where value * rate < min_commission still pays min."""
        result = calc_commission(5000.0, 0.0003, 0.0, 5.0)
        self.assertAlmostEqual(result, 5.0)

    def test_large_order_no_min(self):
        """Large order where value * rate exceeds min_commission."""
        # 100000 * 0.0003 = 30.0 > 5.0
        result = calc_commission(100000.0, 0.0003, 0.0, 5.0)
        self.assertAlmostEqual(result, 30.0)


# ---------------------------------------------------------------------------
# calc_slippage
# ---------------------------------------------------------------------------
class TestCalcSlippage(unittest.TestCase):
    """Per-share fixed vs proportional slippage."""

    def test_fixed_slippage(self):
        """FixedSlippage: slippage = amount * value."""
        slip = calc_slippage(10000.0, 1000, FixedSlippage(0.01))
        self.assertAlmostEqual(slip, 10.0)

    def test_price_related_slippage(self):
        """PriceRelatedSlippage: slippage = order_value * value."""
        slip = calc_slippage(10000.0, 1000, PriceRelatedSlippage(0.001))
        self.assertAlmostEqual(slip, 10.0)


# ---------------------------------------------------------------------------
# apply_cost
# ---------------------------------------------------------------------------
class TestApplyCost(unittest.TestCase):
    """Full trade cost application: cash flows inclusive of costs."""

    def test_buy_with_cost(self):
        """Buy: cash deducted includes commission + slippage."""
        cost = OrderCost()
        slip = FixedSlippage(0.01)
        result = apply_cost(10000.0, 1000, True, cost, slip)
        # commission = max(10000*0.0003, 5.0) + 0 = 5.0
        # slippage = 1000 * 0.01 = 10.0
        # total = 15.0
        # net_value = -(10000 + 15) = -10015.0
        self.assertAlmostEqual(result["commission"], 5.0)
        self.assertAlmostEqual(result["slippage"], 10.0)
        self.assertAlmostEqual(result["total_cost"], 15.0)
        self.assertAlmostEqual(result["net_value"], -10015.0)

    def test_sell_with_cost(self):
        """Sell: cash received is net of commission + stamp tax + slippage."""
        cost = OrderCost()
        slip = FixedSlippage(0.01)
        result = apply_cost(10000.0, 1000, False, cost, slip)
        # commission = max(10000*0.0003, 5.0) + 10000*0.001 = 5.0 + 10.0 = 15.0
        # slippage = 1000 * 0.01 = 10.0
        # total = 25.0
        # net_value = 10000 - 25.0 = 9975.0
        self.assertAlmostEqual(result["commission"], 15.0)
        self.assertAlmostEqual(result["slippage"], 10.0)
        self.assertAlmostEqual(result["total_cost"], 25.0)
        self.assertAlmostEqual(result["net_value"], 9975.0)

    def test_full_roundtrip(self):
        """Buy then sell at a higher price: roundtrip net = gross PnL - total costs."""
        cost = OrderCost()
        slip = FixedSlippage(0.01)

        buy = apply_cost(10000.0, 1000, True, cost, slip)
        sell = apply_cost(10500.0, 1000, False, cost, slip)

        roundtrip_net = buy["net_value"] + sell["net_value"]
        gross_pnl = 10500.0 - 10000.0
        total_costs = buy["total_cost"] + sell["total_cost"]
        self.assertAlmostEqual(roundtrip_net, gross_pnl - total_costs)


if __name__ == "__main__":
    unittest.main()
