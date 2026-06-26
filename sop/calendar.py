"""A股交易日历。从 baostock 获取，降级为静态日历。"""
from __future__ import annotations
from datetime import date, datetime, timedelta
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)

# 已知 A 股休市日期（2020-2030 静态补丁，baostock 不可用时降级使用）
_STATIC_HOLIDAYS: set[str] = set()


def _load_static_holidays() -> None:
    """从 baostock 拉取交易日历，失败则用周一到周五近似。"""
    global _STATIC_HOLIDAYS
    try:
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(lg.error_msg)
        rs = bs.query_trade_dates(start_date="1990-01-01", end_date="2030-12-31")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        bs.logout()
        all_dates: set[str] = set()
        for row in rows:
            d, is_trading = row[0], row[1]
            if is_trading == "0":
                _STATIC_HOLIDAYS.add(d)
            else:
                all_dates.add(d)
        _ALL_TRADING_DAYS.update(all_dates)
        logger.info("从 baostock 加载交易日历: %d 个交易日, %d 个节假日", len(all_dates), len(_STATIC_HOLIDAYS))
    except Exception as e:
        logger.warning("baostock 交易日历加载失败 (%s)，降级为周一到周五近似", e)
        _STATIC_HOLIDAYS = set()


_ALL_TRADING_DAYS: set[str] = set()
_CALENDAR_LOADED = False


def _ensure_calendar() -> None:
    global _CALENDAR_LOADED
    if not _CALENDAR_LOADED:
        _load_static_holidays()
        _CALENDAR_LOADED = True


@lru_cache(maxsize=512)
def is_trading_day(d: str) -> bool:
    """判断是否为 A 股交易日。d 格式: YYYY-MM-DD"""
    _ensure_calendar()
    if _ALL_TRADING_DAYS:
        return d in _ALL_TRADING_DAYS
    dt = date.fromisoformat(d)
    if dt.weekday() >= 5:  # 周六日
        return False
    return d not in _STATIC_HOLIDAYS


def next_trading_day(d: str, n: int = 1) -> str:
    """d 之后的第 n 个交易日。n 可为负数表示向前找。"""
    _ensure_calendar()
    dt = date.fromisoformat(d)
    step = 1 if n > 0 else -1
    found = 0
    target = abs(n)
    while found < target:
        dt = dt + timedelta(days=step)
        if is_trading_day(dt.isoformat()):
            found += 1
    return dt.isoformat()


def prev_trading_day(d: str, n: int = 1) -> str:
    """d 之前的第 n 个交易日。"""
    return next_trading_day(d, -n)


def trading_days_between(start: str, end: str) -> list[str]:
    """返回 start 到 end 之间的所有交易日（含两端）。"""
    _ensure_calendar()
    days: list[str] = []
    dt = date.fromisoformat(start)
    end_dt = date.fromisoformat(end)
    while dt <= end_dt:
        ds = dt.isoformat()
        if is_trading_day(ds):
            days.append(ds)
        dt = dt + timedelta(days=1)
    return days


def next_rebalance_date(d: str, frequency: str = "monthly") -> str:
    """计算 d 之后的下一个调仓日。

    frequency: 'monthly' → 下月最后一个交易日
               'quarterly' → 下季度最后一个交易日
    """
    _ensure_calendar()
    dt = date.fromisoformat(d)

    if frequency == "quarterly":
        month = ((dt.month - 1) // 3 + 1) * 3 + 1  # 下季度第一个月
        year = dt.year + (1 if month > 12 else 0)
        if month > 12:
            month -= 12
    else:  # monthly
        year, month = dt.year, dt.month + 1
        if month > 12:
            year += 1
            month = 1

    # 找目标月的最后一个交易日
    last_day = date(year, month, 1) + timedelta(days=31)
    last_day = last_day.replace(day=1) - timedelta(days=1)
    while last_day > date(year, month, 1) - timedelta(days=1):
        if is_trading_day(last_day.isoformat()):
            return last_day.isoformat()
        last_day = last_day - timedelta(days=1)
    return d  # 不应到达
