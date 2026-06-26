"""Commission and slippage models for A-share trading."""

from dataclasses import dataclass


@dataclass
class OrderCost:
    """费率模型（A股默认值）。"""
    open_commission: float = 0.0003
    close_commission: float = 0.0003
    open_tax: float = 0.0
    close_tax: float = 0.001
    min_commission: float = 5.0


@dataclass
class FixedSlippage:
    """每股固定滑点（元）。"""
    value: float = 0.01


@dataclass
class PriceRelatedSlippage:
    """按成交金额比例滑点。"""
    value: float = 0.001


def calc_commission(value: float, rate: float, tax_rate: float, min_comm: float) -> float:
    """计算总交易费用 = max(佣金, 最低佣金) + 印花税。"""
    return max(value * rate, min_comm) + value * tax_rate


def calc_slippage(value: float, amount: int, slippage) -> float:
    """计算滑点成本，同时支持 FixedSlippage 和 PriceRelatedSlippage。"""
    if isinstance(slippage, FixedSlippage):
        return amount * slippage.value
    return value * slippage.value


def apply_cost(order_value: float, amount: int, is_buy: bool, order_cost: OrderCost, slippage) -> dict:
    """计算一笔交易的全部成本，返回净现金流及相关费用。

    Parameters
    ----------
    order_value : float
        订单金额（正数）。
    amount : int
        成交数量。
    is_buy : bool
        True 买入，False 卖出。
    order_cost : OrderCost
        费率模型。
    slippage : FixedSlippage | PriceRelatedSlippage
        滑点模型。

    Returns
    -------
    dict
        {net_value, commission, slippage, total_cost}
        net_value 为净现金流（正 = 流入，负 = 流出）。
    """
    comm = calc_commission(
        order_value,
        order_cost.open_commission if is_buy else order_cost.close_commission,
        order_cost.open_tax if is_buy else order_cost.close_tax,
        order_cost.min_commission,
    )
    slip = calc_slippage(order_value, amount, slippage)
    total = comm + slip
    net_value = -(order_value + total) if is_buy else order_value - total
    return dict(net_value=net_value, commission=comm, slippage=slip, total_cost=total)
