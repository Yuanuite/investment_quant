"""Fine-grained tests for each execution-layer risk guard.

Tests cover LotRoundingGuard, PriceLimitGuard, DelistGuard, and SuspensionGuard.
Each guard class has 5+ test methods covering normal, edge, and rejection paths.
"""
import unittest

from risk.execution_guards import (
    DelistGuard,
    LotRoundingGuard,
    PriceLimitGuard,
    SuspensionGuard,
)
from sop.schemas import AlphaSignal, PortfolioState


def _signal(symbol: str = "000001", side: str = "buy",
            confidence: float = 1.0) -> AlphaSignal:
    return AlphaSignal(
        symbol=symbol,
        timestamp="2026-06-26T10:00:00",
        side=side,
        expected_return=0.05,
        confidence=confidence,
        model_name="test",
    )


def _portfolio(equity: float = 100000.0,
               positions: dict[str, float] | None = None) -> PortfolioState:
    return PortfolioState(
        cash=equity,
        positions=positions or {},
        equity=equity,
        timestamp="2026-06-26T10:00:00",
    )


# ───────────────────────────── LotRoundingGuard ─────────────────────────────


class TestLotRoundingGuard(unittest.TestCase):
    """手数取整守卫：买入向下取整，卖出碎片触发清仓，超持仓截断。"""

    def test_round_to_100_for_main_board_buy(self):
        """主板买入：向下取整到 100 的整数倍。"""
        guard = LotRoundingGuard(board="main")
        sig = _signal(side="buy", confidence=0.8)
        port = _portfolio(equity=100_000)
        prices = {"000001": 15.0}

        dec = guard.check(sig, port, prices)

        # proposed = int(100000 * 0.10 * 0.8 / 15.0) = int(533.33) = 533
        # rounded = (533 // 100) * 100 = 500
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 500.0)
        self.assertIn("rounded_to_lot", dec.reason)

    def test_round_to_200_for_star_board_buy(self):
        """科创板买入：向下取整到 200 的整数倍。"""
        guard = LotRoundingGuard(board="star")
        sig = _signal(side="buy", confidence=0.8)
        port = _portfolio(equity=100_000)
        prices = {"000001": 15.0}

        dec = guard.check(sig, port, prices)

        # proposed = int(100000 * 0.10 * 0.8 / 15.0) = 533
        # rounded = (533 // 200) * 200 = 400
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 400.0)
        self.assertIn("rounded_to_lot", dec.reason)

    def test_sell_fractional_remaining_triggers_full_clear(self):
        """卖出后剩余不足一手则触发碎股清仓。"""
        guard = LotRoundingGuard(board="main")
        # equity * confidence / price < available 的场景
        sig = _signal(side="sell", confidence=0.1)
        port = _portfolio(equity=100_000, positions={"000001": 150})
        prices = {"000001": 100.0}

        dec = guard.check(sig, port, prices)

        # sell_amount = min(150, 100000 * 0.1 / 100.0) = min(150, 100) = 100
        # remaining = 150 - 100 = 50,  0 < 50 < 100
        # → sell_amount = available = 150
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 150)
        self.assertIn("sell_adjusted", dec.reason)

    def test_sell_amount_truncated_to_available(self):
        """卖出数量超出持仓时截断到可用持仓。"""
        guard = LotRoundingGuard(board="main")
        sig = _signal(side="sell", confidence=1.0)
        port = _portfolio(equity=100_000, positions={"000001": 50})
        prices = {"000001": 10.0}

        dec = guard.check(sig, port, prices)

        # sell_amount = min(50, 100000 * 1.0 / 10.0) = min(50, 10000) = 50
        # remaining = 50 - 50 = 0, no fractional trigger
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 50)
        self.assertIn("sell_adjusted", dec.reason)

    def test_zero_amount_rejected(self):
        """买入可买手数为 0 时被拒绝。"""
        guard = LotRoundingGuard(board="main")
        sig = _signal(side="buy", confidence=0.1)
        port = _portfolio(equity=1000)
        prices = {"000001": 1000.0}

        dec = guard.check(sig, port, prices)

        # proposed = int(1000 * 0.10 * 0.1 / 1000.0) = int(0.01) = 0
        # rounded = 0, proposed = 0, so we skip the > 0 special block
        # rounded == 0 → rejected
        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("lot_rounding", dec.reason)

    def test_invalid_price_or_equity_rejected(self):
        """价格为 0 或权益为 0 时直接拒绝。"""
        guard = LotRoundingGuard(board="main")
        sig = _signal(side="buy")

        # 价格为 0 的情况
        dec = guard.check(sig, _portfolio(equity=100_000), {"000001": 0.0})
        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("invalid_price_or_equity", dec.reason)

        # 权益为 0 的情况
        dec = guard.check(sig, _portfolio(equity=0), {"000001": 10.0})
        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("invalid_price_or_equity", dec.reason)

    def test_sell_exact_lot_maintained(self):
        """卖出完整的整手，剩余恰好为 0，不触发碎股清仓。"""
        guard = LotRoundingGuard(board="main")
        sig = _signal(side="sell", confidence=1.0)
        port = _portfolio(equity=10_000, positions={"000001": 200})
        prices = {"000001": 10.0}

        dec = guard.check(sig, port, prices)

        # sell_amount = min(200, 10000 * 1.0 / 10.0) = min(200, 1000) = 200
        # remaining = 0, not in (0, 100), no clear
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 200)

    def test_board_selection(self):
        """构造时传入无效 board 抛出 ValueError。"""
        with self.assertRaises(ValueError):
            LotRoundingGuard(board="unknown")


# ────────────────────────────── PriceLimitGuard ─────────────────────────────


class TestPriceLimitGuard(unittest.TestCase):
    """涨跌停价格守卫：涨停拒绝买入，跌停拒绝卖出。"""

    def test_buy_at_limit_up_rejected(self):
        """买入：当前价格触及涨停价时拒绝。"""
        guard = PriceLimitGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 11.0, "000001_limit_up": 11.0}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("limit_up", dec.reason)

    def test_sell_at_limit_down_rejected(self):
        """卖出：当前价格触及跌停价时拒绝。"""
        guard = PriceLimitGuard()
        sig = _signal(side="sell")
        port = _portfolio()
        prices = {"000001": 9.0, "000001_limit_down": 9.0}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("limit_down", dec.reason)

    def test_normal_price_approved(self):
        """正常价格（既不涨停也不跌停）通过。"""
        guard = PriceLimitGuard()
        port = _portfolio()

        # 正常买入
        dec = guard.check(_signal(side="buy"), port,
                          {"000001": 10.5, "000001_limit_up": 11.0})
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 1.0)

        # 正常卖出
        dec = guard.check(_signal(side="sell"), port,
                          {"000001": 9.5, "000001_limit_down": 9.0})
        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 1.0)

    def test_missing_limit_data_approved(self):
        """涨跌停价缺失时使用默认 ±10% 推算，正常运行。"""
        guard = PriceLimitGuard(default_limit_pct=0.10)
        port = _portfolio()

        # 买入：price=10.0, 默认 limit_up=11.0, price < limit_up → 通过
        dec = guard.check(_signal(side="buy"), port,
                          {"000001": 10.0})
        self.assertTrue(dec.approved)

        # 卖出：price=10.0, 默认 limit_down=9.0, price > limit_down → 通过
        dec = guard.check(_signal(side="sell"), port,
                          {"000001": 10.0})
        self.assertTrue(dec.approved)

    def test_buy_well_below_limit_up_approved(self):
        """买入价远低于涨停价，通过。"""
        guard = PriceLimitGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_limit_up": 12.0}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)

    def test_sell_well_above_limit_down_approved(self):
        """卖出价远高于跌停价，通过。"""
        guard = PriceLimitGuard()
        sig = _signal(side="sell")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_limit_down": 8.0}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)

    def test_no_price_data_approved(self):
        """价格数据缺失时优雅降级：通过（不做阻断）。"""
        guard = PriceLimitGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {}

        dec = guard.check(sig, port, prices)

        # price = 0, price <= 0 → 直接返回通过
        self.assertTrue(dec.approved)
        self.assertIn("no_price_data", dec.reason)

    def test_buy_price_exceeds_limit_up_rejected(self):
        """买入价超过涨停价时拒绝。"""
        guard = PriceLimitGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 12.0, "000001_limit_up": 11.0}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("limit_up", dec.reason)

    def test_sell_price_below_limit_down_rejected(self):
        """卖出价低于跌停价时拒绝。"""
        guard = PriceLimitGuard()
        sig = _signal(side="sell")
        port = _portfolio()
        prices = {"000001": 8.0, "000001_limit_down": 9.0}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("limit_down", dec.reason)


# ──────────────────────────────── DelistGuard ────────────────────────────────


class TestDelistGuard(unittest.TestCase):
    """退市股票守卫：买入退市股拒绝，卖出允许。"""

    def test_buy_delisted_rejected(self):
        """买入名称含"退"的股票被拒绝。"""
        guard = DelistGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 1.0, "000001_name": "*ST 退市股"}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("delisting", dec.reason)

    def test_sell_delisted_allowed(self):
        """卖出名称含"退"的股票允许（已持仓需要平仓）。"""
        guard = DelistGuard()
        sig = _signal(side="sell")
        port = _portfolio()
        prices = {"000001": 1.0, "000001_name": "*ST 退市股"}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)
        self.assertEqual(dec.size, 1.0)
        self.assertIn("not_buy", dec.reason)

    def test_normal_stock_approved(self):
        """买入正常股票通过。"""
        guard = DelistGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_name": "平安银行"}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)
        self.assertIn("ok", dec.reason)

    def test_buy_missing_name_approved(self):
        """买入股票时名称数据缺失，默认通过（无退市标记）。"""
        guard = DelistGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0}

        # prices 中不包含 _name 键，默认空字符串，"退" not in "" → 通过
        dec = guard.check(sig, port, prices)
        self.assertTrue(dec.approved)

    def test_buy_empty_name_approved(self):
        """买入股票时名称为空字符串，通过。"""
        guard = DelistGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_name": ""}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)

    def test_hold_signal_always_approved(self):
        """非买入信号（hold）直接通过，不做名称检查。"""
        guard = DelistGuard()
        sig = _signal(side="hold")
        port = _portfolio()
        prices = {"000001": 1.0, "000001_name": "退市"}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)
        self.assertIn("not_buy", dec.reason)


# ───────────────────────────── SuspensionGuard ──────────────────────────────


class TestSuspensionGuard(unittest.TestCase):
    """停牌守卫：成交量 0 或停牌标记为真时拒绝交易。"""

    def test_suspended_stock_rejected(self):
        """停牌标记为 1.0 时拒绝交易。"""
        guard = SuspensionGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_volume": 1_000_000,
                  "000001_suspended": 1.0}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("suspended", dec.reason)

    def test_zero_volume_rejected(self):
        """成交量为 0 时拒绝交易。"""
        guard = SuspensionGuard()
        sig = _signal(side="sell")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_volume": 0.0}

        dec = guard.check(sig, port, prices)

        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)
        self.assertIn("suspended", dec.reason)

    def test_normal_stock_approved(self):
        """正常股票（成交量 > 0 且无停牌标记）通过。"""
        guard = SuspensionGuard()
        port = _portfolio()

        for side in ("buy", "sell"):
            with self.subTest(side=side):
                sig = _signal(side=side)
                prices = {"000001": 10.0, "000001_volume": 500_000}
                dec = guard.check(sig, port, prices)
                self.assertTrue(dec.approved)
                self.assertIn("ok", dec.reason)

    def test_suspended_flag_false_approved(self):
        """停牌标记为 0.0 且成交量正常时通过。"""
        guard = SuspensionGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_volume": 500_000,
                  "000001_suspended": 0.0}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)

    def test_missing_data_approved(self):
        """停牌/成交量数据完全缺失时通过（优雅降级）。"""
        guard = SuspensionGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0}

        dec = guard.check(sig, port, prices)

        # volume 和 suspended 均为 None，is_suspended 保持 False
        self.assertTrue(dec.approved)

    def test_partial_data_volume_only_positive_approved(self):
        """仅有成交量数据且 > 0 时通过。"""
        guard = SuspensionGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_volume": 1000}

        dec = guard.check(sig, port, prices)

        self.assertTrue(dec.approved)

    def test_zero_volume_with_not_suspended_flag_rejected(self):
        """成交量为 0 但停牌标记为 0.0 时仍拒绝（成交量优先判定）。"""
        guard = SuspensionGuard()
        sig = _signal(side="buy")
        port = _portfolio()
        prices = {"000001": 10.0, "000001_volume": 0.0,
                  "000001_suspended": 0.0}

        dec = guard.check(sig, port, prices)

        # volume == 0.0 使 is_suspended = True
        self.assertFalse(dec.approved)
        self.assertEqual(dec.size, 0)


if __name__ == "__main__":
    unittest.main()
