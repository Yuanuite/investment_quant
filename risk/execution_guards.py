"""执行层风控守卫：交易执行前的零批、涨跌停、退市、停牌、T+0/T+1 检查。

所有守卫遵循 BaseRiskGuard 模式，与 apply_risk_chain 兼容。
扩展约定：prices dict 除 ``{symbol}: current_price`` 外，额外提供后缀键：

- ``{symbol}_limit_up`` / ``{symbol}_limit_down``  — 涨跌停价
- ``{symbol}_volume``                                — 成交量
- ``{symbol}_suspended``                             — 停牌标记 (1.0/0.0)
- ``{symbol}_name``                                  — 股票中文名称
- ``{symbol}_enable_amount``                         — 可卖数量（TPlusOneGuard 写入）
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from risk import BaseRiskGuard
from sop.schemas import AlphaSignal, PortfolioState, RiskDecision

logger = logging.getLogger(__name__)


class LotRoundingGuard(BaseRiskGuard):
    """零批/手数取整守卫。

    买入时向下取整到整手；卖出时若剩余不足一手则全清；
    卖出数量超出持仓时截断。
    """
    name = "lot_rounding"

    LOT_SIZES = {"main": 100, "star": 200}

    def __init__(self, board: str = "main"):
        if board not in self.LOT_SIZES:
            raise ValueError(f"Unknown board '{board}', expected one of {list(self.LOT_SIZES)}")
        self.board = board
        self.lot_size = self.LOT_SIZES[board]

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, Any]) -> RiskDecision:
        price = prices.get(signal.symbol, 0)
        if price <= 0 or portfolio.equity <= 0:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0, "lot_rounding: invalid_price_or_equity")

        available = portfolio.positions.get(signal.symbol, 0)
        # 买入：向下取整到整手
        if signal.side == "buy":
            proposed_shares = int(portfolio.equity * 0.10 * signal.confidence / price)
            rounded = (proposed_shares // self.lot_size) * self.lot_size
            if rounded < self.lot_size and proposed_shares > 0:
                rounded = 0
            if rounded == 0:
                return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                    f"lot_rounding: proposed={proposed_shares} < 1 lot({self.lot_size})")
            logger.debug("LotRoundingGuard: buy %s proposed=%d rounded=%d", signal.symbol, proposed_shares, rounded)
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, float(rounded),
                                f"lot_rounding: rounded_to_lot={rounded}")
        # 卖出
        if signal.side == "sell":
            sell_amount = min(available, portfolio.equity * signal.confidence / price)
            remaining = available - sell_amount
            if 0 < remaining < self.lot_size:
                logger.debug("LotRoundingGuard: sell %s remaining=%.2f < 1 lot, clearing all", signal.symbol, remaining)
                sell_amount = available
            if sell_amount <= 0:
                return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0, "lot_rounding: nothing_to_sell")
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, sell_amount,
                                f"lot_rounding: sell_adjusted={sell_amount}")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "lot_rounding: ok")


class PriceLimitGuard(BaseRiskGuard):
    """涨跌停价格守卫。

    若涨停则拒绝买入，若跌停则拒绝卖出。
    涨跌停价从 ``prices`` dict 的 ``{symbol}_limit_up`` / ``{symbol}_limit_down`` 读取，
    缺失时按 A 股默认 ±10% 推算。
    """
    name = "price_limit"

    def __init__(self, default_limit_pct: float = 0.10):
        self.default_limit_pct = default_limit_pct

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, Any]) -> RiskDecision:
        price = prices.get(signal.symbol, 0)
        if price <= 0:
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "price_limit: no_price_data")

        limit_up = prices.get(f"{signal.symbol}_limit_up", price * (1 + self.default_limit_pct))
        limit_down = prices.get(f"{signal.symbol}_limit_down", price * (1 - self.default_limit_pct))

        if signal.side == "buy" and price >= limit_up:
            logger.info("PriceLimitGuard: REJECT buy %s at %.2f >= limit_up %.2f", signal.symbol, price, limit_up)
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                f"price_limit: price={price:.2f} >= limit_up={limit_up:.2f}")
        if signal.side == "sell" and price <= limit_down:
            logger.info("PriceLimitGuard: REJECT sell %s at %.2f <= limit_down %.2f", signal.symbol, price, limit_down)
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                f"price_limit: price={price:.2f} <= limit_down={limit_down:.2f}")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "price_limit: ok")


class DelistGuard(BaseRiskGuard):
    """退市股票守卫。

    买入时若股票名称包含"退"则拒绝（买入退市股风险极高）；
    卖出时允许（持有了就需要平仓）。
    股票名称从 ``prices`` dict 的 ``{symbol}_name`` 键读取。
    """
    name = "delist"

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, Any]) -> RiskDecision:
        if signal.side != "buy":
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "delist: not_buy")

        stock_name: str = str(prices.get(f"{signal.symbol}_name", "") or "")
        if "退" in stock_name:
            logger.info("DelistGuard: REJECT buy %s (name='%s' contains '退')", signal.symbol, stock_name)
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                f"delist: stock '{stock_name}' is delisting")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "delist: ok")


class SuspensionGuard(BaseRiskGuard):
    """停牌守卫。

    若成交量 == 0 或停牌标记为真，拒绝买入和卖出。
    数据从 ``prices`` dict 的 ``{symbol}_volume`` 和 ``{symbol}_suspended`` 读取。
    """
    name = "suspension"

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, Any]) -> RiskDecision:
        volume = prices.get(f"{signal.symbol}_volume", None)
        suspended = prices.get(f"{signal.symbol}_suspended", None)

        is_suspended = False
        if suspended is not None and float(suspended) == 1.0:
            is_suspended = True
        if volume is not None and float(volume) == 0.0:
            is_suspended = True

        if is_suspended:
            logger.info("SuspensionGuard: REJECT %s %s (suspended)", signal.side, signal.symbol)
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0, "suspension: stock is suspended")
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "suspension: ok")


class TPlusOneGuard(BaseRiskGuard):
    """T+0/T+1 交易制度守卫。

    针对 A 股 T+1 与部分 ETF T+0 的差异，在买入时决定当日可否卖出：
      - T+0 ETF：可立即卖出，``prices[{symbol}_enable_amount] = amount``
      - T+1 股票：当日不可卖出，``prices[{symbol}_enable_amount] = 0``
    卖出信号始终允许（卖出已有持仓不受此限制）。

    T+0 ETF 清单通过 ① 内置已知代码 ② ``data/T0型ETF.csv`` 文件合并得到。
    CSV 为 ``code,name`` 两列的 UTF-8 文件，代码可含 ``.SZ`` / ``.SH`` 后缀。
    """
    name = "t_plus_one"

    # 内置已知 T+0 ETF 代码（不含交易所后缀）
    _KNOWN_T0: frozenset[str] = frozenset({
        "159937", "518880",  # 黄金ETF
        "511010", "511260",  # 债券ETF
        "513100", "513500",  # 跨境ETF
        "159941", "159920",  # 跨境ETF
        "511880", "511990",  # 货币ETF
        "513050",            # 中概互联ETF
        "159605",            # 中概互联ETF
    })

    _t0_codes: set[str] = set()

    def __init__(self, csv_path: str = "data/T0型ETF.csv"):
        if not TPlusOneGuard._t0_codes:
            TPlusOneGuard._load_t0_codes(csv_path)
        self.csv_path = csv_path

    @classmethod
    def _load_t0_codes(cls, csv_path: str) -> None:
        """从 CSV 文件加载 T+0 ETF 代码（类级别，全局只加载一次）。"""
        cls._t0_codes = set(cls._KNOWN_T0)
        csv_file = Path(csv_path)
        if csv_file.exists():
            with csv_file.open(encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    code = (row.get("code") or "").strip()
                    if code:
                        cls._t0_codes.add(code)
            logger.info("TPlusOneGuard: loaded %d T+0 codes from %s", len(cls._t0_codes), csv_file)
        else:
            logger.warning("TPlusOneGuard: CSV not found at %s, using built-in %d codes",
                          csv_file, len(cls._t0_codes))

    @staticmethod
    def _normalize_code(symbol: str) -> str:
        """提取纯证券代码，去掉 .SZ / .SH 等交易所后缀。"""
        return symbol.split(".")[0] if "." in symbol else symbol

    def _is_t0(self, symbol: str) -> bool:
        """判断 ``symbol`` 是否为 T+0 ETF。

        先完整匹配（含后缀，如 ``159937.SZ``），再匹配纯代码（``159937``）。
        """
        if symbol in TPlusOneGuard._t0_codes:
            return True
        code = self._normalize_code(symbol)
        return code in TPlusOneGuard._t0_codes

    def check(self, signal: AlphaSignal, portfolio: PortfolioState, prices: dict[str, Any]) -> RiskDecision:
        price = prices.get(signal.symbol, 0)
        if price <= 0 or portfolio.equity <= 0:
            return RiskDecision(signal.symbol, signal.timestamp, signal, False, 0,
                                "t_plus_one: invalid_price_or_equity")

        if signal.side == "buy":
            # 估算拟买入数量（与 LotRoundingGuard 的 sizing 逻辑一致）
            proposed = portfolio.equity * 0.10 * signal.confidence / price
            is_t0 = self._is_t0(signal.symbol)
            enable_amount = proposed if is_t0 else 0.0
            prices[f"{signal.symbol}_enable_amount"] = enable_amount
            logger.debug("TPlusOneGuard: buy %s is_t0=%s enable_amount=%.2f", signal.symbol, is_t0, enable_amount)
            return RiskDecision(signal.symbol, signal.timestamp, signal, True, proposed,
                                f"t_plus_one: T+0={is_t0}, enable_amount={enable_amount:.2f}")

        # sell / hold — always allowed
        return RiskDecision(signal.symbol, signal.timestamp, signal, True, 1.0, "t_plus_one: ok")
