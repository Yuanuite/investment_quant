"""双源 A 股数据获取层。

BaoStock（主力）：历史 K 线行情 + 复权因子 — 稳定、完整、无需 token
Tushare（补充）：财务/基本面深度数据（ROE、PE/PB、利润表等）

复权策略：获取不复权原始价 + 独立复权因子 → 自行计算复权价。
绝不直接使用任何接口返回的现成前复权数据。
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
import logging
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sop.schemas import Bar

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 复权因子
# ---------------------------------------------------------------------------

@dataclass
class AdjustmentFactor:
    """单日的复权因子记录。"""
    date: str
    factor: float  # 累计复权因子（前复权 = close * factor / latest_factor）
    cash_div: float = 0.0   # 每股现金分红
    stock_div: float = 0.0  # 每股送转股


def calc_forward_adjusted(raw_prices: list[float], factors: list[float]) -> list[float]:
    """前复权：最新价 = 实际市场价，历史价按因子等比缩放。"""
    if not factors or factors[-1] == 0:
        return list(raw_prices)
    latest = factors[-1]
    return [p * f / latest for p, f in zip(raw_prices, factors)]


def calc_backward_adjusted(raw_prices: list[float], factors: list[float]) -> list[float]:
    """后复权：IPO 价保持不变，最新价按因子等比放大。"""
    if not factors or factors[0] == 0:
        return list(raw_prices)
    base = factors[0]
    return [p * f / base for p, f in zip(raw_prices, factors)]


# ---------------------------------------------------------------------------
# BaoStock K 线获取器（主力）
# ---------------------------------------------------------------------------

class BaoStockFetcher:
    """BaoStock 历史 K 线数据获取。

    用法:
        fetcher = BaoStockFetcher()
        bars = fetcher.get_kline("sh.600000", "2020-01-01", "2025-12-31", "forward")
        # bars 中的 open/high/low/close 已经是自行计算的复权价
    """

    def __init__(self):
        self._logged_in = False

    def _login(self) -> None:
        if self._logged_in:
            return
        try:
            import baostock as bs
            lg = bs.login()
            if lg.error_code != "0":
                logger.warning("BaoStock 登录失败: %s %s", lg.error_code, lg.error_msg)
            else:
                self._logged_in = True
                logger.info("BaoStock 登录成功")
        except ImportError:
            logger.warning("baostock 未安装，请执行: pip install baostock")
        except Exception as e:
            logger.warning("BaoStock 登录异常: %s", e)

    def _logout(self) -> None:
        if not self._logged_in:
            return
        try:
            import baostock as bs
            bs.logout()
        except Exception:
            pass
        self._logged_in = False

    def get_kline(
        self,
        code: str,
        start: str,
        end: str,
        adjustment: str = "forward",
        frequency: str = "d",
    ) -> list[Bar]:
        """获取不复权 K 线 + 独立复权因子 → 自行计算复权价 → 输出 Bar 列表。

        Args:
            code: BaoStock 代码格式，如 "sh.600000" / "sz.000001"
            start: 起始日期 YYYY-MM-DD
            end: 结束日期 YYYY-MM-DD
            adjustment: "forward" | "backward" | "none"
            frequency: "d" | "w" | "m"
        """
        self._login()
        try:
            import baostock as bs

            # 1) 获取不复权 K 线（标准字段，不含 factor）
            fields = "date,open,high,low,close,volume,amount"
            rs = bs.query_history_k_data_plus(
                code, fields, start_date=start, end_date=end,
                frequency=frequency, adjustflag="3",  # "3" = 不复权
            )
            if rs.error_code != "0":
                logger.error("BaoStock K线查询失败 [%s]: %s", code, rs.error_msg)
                return []

            rows: list[list[str]] = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                logger.warning("BaoStock K线无数据: %s (%s ~ %s)", code, start, end)
                return []

            # 2) 单独获取复权因子
            factor_map: dict[str, float] = {}
            if adjustment != "none":
                factor_map = self._fetch_adjust_factors(code, start, end)

            # 3) 提取原始价格
            dates = [r[0] for r in rows]
            opens = [float(r[1]) for r in rows]
            highs = [float(r[2]) for r in rows]
            lows = [float(r[3]) for r in rows]
            closes = [float(r[4]) for r in rows]
            volumes = [float(r[5]) if r[5] else 0.0 for r in rows]
            amounts = [float(r[6]) if r[6] else 0.0 for r in rows]

            # 4) 自行计算复权价（逐日匹配复权因子）
            if adjustment == "none" or not factor_map:
                adj_opens, adj_highs, adj_lows, adj_closes = opens, highs, lows, closes
            else:
                factors = self._align_factors(dates, factor_map)
                if adjustment == "backward":
                    adj_opens = calc_backward_adjusted(opens, factors)
                    adj_highs = calc_backward_adjusted(highs, factors)
                    adj_lows = calc_backward_adjusted(lows, factors)
                    adj_closes = calc_backward_adjusted(closes, factors)
                else:  # forward
                    adj_opens = calc_forward_adjusted(opens, factors)
                    adj_highs = calc_forward_adjusted(highs, factors)
                    adj_lows = calc_forward_adjusted(lows, factors)
                    adj_closes = calc_forward_adjusted(closes, factors)

            # 5) 构造 Bar 列表
            bars = []
            for i in range(len(rows)):
                vwap = amounts[i] / max(volumes[i], 1)
                bars.append(Bar(
                    symbol=code,
                    timestamp=f"{dates[i]}T00:00:00",
                    open=round(adj_opens[i], 4),
                    high=round(adj_highs[i], 4),
                    low=round(adj_lows[i], 4),
                    close=round(adj_closes[i], 4),
                    volume=round(volumes[i], 2),
                    up_limit=0.0,
                    down_limit=0.0,
                    extra={"vwap": round(vwap, 4)},
                ))
            logger.info("BaoStock [%s]: %d bars (%s ~ %s), 复权=%s, 因子记录=%d",
                        code, len(bars), start, end, adjustment, len(factor_map))
            return bars
        except Exception as e:
            logger.error("BaoStock K线获取异常 [%s]: %s", code, e)
            return []
        finally:
            self._logout()

    def _fetch_adjust_factors(self, code: str, start: str, end: str) -> dict[str, float]:
        """通过 query_adjust_factor 获取复权因子，返回 {date: factor} 字典。"""
        try:
            import baostock as bs
            rs = bs.query_adjust_factor(code, start_date=start, end_date=end)
            if rs.error_code != "0":
                logger.warning("复权因子查询失败 [%s]: %s", code, rs.error_msg)
                return {}
            factor_map: dict[str, float] = {}
            while rs.next():
                row = rs.get_row_data()
                # row: [divid_operate_date, forecast_after_divid, adjust_factor, ...]
                if len(row) >= 3 and row[2]:
                    factor_map[row[0]] = float(row[2])
            return factor_map
        except Exception as e:
            logger.warning("复权因子查询异常 [%s]: %s", code, e)
            return {}

    @staticmethod
    def _align_factors(dates: list[str], factor_map: dict[str, float]) -> list[float]:
        """将复权因子按 K 线日期对齐，前向填充。

        query_adjust_factor 只在除权除息日返回记录。对于无除权的日期，
        使用前一个除权日的因子值（前向填充）。
        """
        sorted_factors = sorted(factor_map.items())  # [(date, factor), ...]
        if not sorted_factors:
            return [1.0] * len(dates)

        factors = []
        fi = 0  # 因子列表的指针
        cur_factor = sorted_factors[0][1]  # 初始因子
        for d in dates:
            # 推进到当日前最后一个除权因子
            while fi < len(sorted_factors) and sorted_factors[fi][0] <= d:
                cur_factor = sorted_factors[fi][1]
                fi += 1
            factors.append(cur_factor)
        return factors

    def get_trade_dates(self, start: str, end: str) -> list[str]:
        """获取交易日列表。"""
        self._login()
        try:
            import baostock as bs
            rs = bs.query_trade_dates(start_date=start, end_date=end)
            if rs.error_code != "0":
                return []
            dates = []
            while rs.next():
                row = rs.get_row_data()
                if row[1] == "1":  # is_trading_day
                    dates.append(row[0])
            return dates
        except Exception as e:
            logger.error("BaoStock 交易日查询异常: %s", e)
            return []
        finally:
            self._logout()

    def get_adjust_factors(self, code: str, start: str, end: str) -> list[AdjustmentFactor]:
        """获取复权因子明细（用于交叉验证）。"""
        self._login()
        try:
            import baostock as bs
            rs = bs.query_adjust_factor(code, start_date=start, end_date=end)
            if rs.error_code != "0":
                return []
            factors = []
            while rs.next():
                row = rs.get_row_data()
                factors.append(AdjustmentFactor(
                    date=row[0],
                    factor=float(row[1]) if len(row) > 1 and row[1] else 1.0,
                    cash_div=float(row[2]) if len(row) > 2 and row[2] else 0.0,
                    stock_div=float(row[3]) if len(row) > 3 and row[3] else 0.0,
                ))
            return factors
        except Exception as e:
            logger.error("BaoStock 复权因子查询异常 [%s]: %s", code, e)
            return []
        finally:
            self._logout()

    def get_stock_list(self, index_code: str = "sh.000905") -> list[str]:
        """获取指数成分股列表。默认 CSI 500 (sh.000905)。"""
        self._login()
        try:
            import baostock as bs
            rs = bs.query_stock_basic(index_code)
            if rs.error_code != "0":
                return []
            codes = []
            while rs.next():
                row = rs.get_row_data()
                if len(row) > 0:
                    codes.append(row[0])
            return codes
        except Exception as e:
            logger.error("BaoStock 成分股查询异常: %s", e)
            return []
        finally:
            self._logout()

    def get_dividend_data(self, code: str, start: str, end: str) -> list[dict]:
        """获取分红送转数据。

        Args:
            code: BaoStock 代码格式，如 "sh.600000" / "sz.000001"
            start: 起始日期 YYYY-MM-DD
            end: 结束日期 YYYY-MM-DD

        Returns:
            每个元素包含除权除息日期、类型、每股送转、现金分红等字段的字典列表。
        """
        self._login()
        try:
            import baostock as bs
            rs = bs.query_dividend_data(code, start_date=start, end_date=end)
            if rs.error_code != "0":
                logger.warning("分红数据查询失败 [%s]: %s", code, rs.error_msg)
                return []
            rows = []
            while rs.next():
                row = rs.get_row_data()
                rows.append({
                    "code": row[0] if len(row) > 0 else "",
                    "divid_operate_date": row[1] if len(row) > 1 else "",
                    "divid_operate_type": row[2] if len(row) > 2 else "",
                    "divid_ratio": float(row[3]) if len(row) > 3 and row[3] else 0.0,
                    "pre_dividend_ratio": float(row[4]) if len(row) > 4 and row[4] else 0.0,
                    "after_dividend_ratio": float(row[5]) if len(row) > 5 and row[5] else 0.0,
                    "divid_sum_cash": float(row[8]) if len(row) > 8 and row[8] else 0.0,
                    "divid_sum_stock": float(row[9]) if len(row) > 9 and row[9] else 0.0,
                    "divid_sum_trans": float(row[10]) if len(row) > 10 and row[10] else 0.0,
                    "divid_pay_date": row[13] if len(row) > 13 else "",
                    "divid_pre_date": row[14] if len(row) > 14 else "",
                    "divid_allot_ratio": float(row[18]) if len(row) > 18 and row[18] else 0.0,
                    "divid_allot_price": float(row[19]) if len(row) > 19 and row[19] else 0.0,
                    "divid_pub_date": row[21] if len(row) > 21 else "",
                })
            return rows
        except Exception as e:
            logger.error("BaoStock 分红数据查询异常 [%s]: %s", code, e)
            return []
        finally:
            self._logout()


# ---------------------------------------------------------------------------
# Tushare 财务数据获取器（补充）
# ---------------------------------------------------------------------------

class TushareFetcher:
    """Tushare 财务/基本面数据获取。

    用法:
        fetcher = TushareFetcher("your_token")
        roe_data = fetcher.get_financial_indicator("000001.SZ", "2020-01-01", "2025-12-31")
    """

    def __init__(self, token: str = ""):
        self.token = token
        self._pro = None

    def _get_pro(self):
        if self._pro is not None:
            return self._pro
        try:
            import tushare as ts
            ts.set_token(self.token)
            self._pro = ts.pro_api()
            return self._pro
        except ImportError:
            logger.warning("tushare 未安装，请执行: pip install tushare")
            return None
        except Exception as e:
            logger.warning("Tushare 初始化失败: %s", e)
            return None

    def get_daily_basic(self, ts_code: str, start: str, end: str) -> list[dict]:
        """获取每日基础指标（PE、PB、换手率等）。

        Args:
            ts_code: Tushare 代码格式，如 "000001.SZ" / "600000.SH"
        """
        pro = self._get_pro()
        if pro is None:
            return []
        try:
            df = pro.daily_basic(
                ts_code=ts_code, start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                fields="trade_date,pe,pe_ttm,pb,ps,ps_ttm,turnover_rate,total_mv"
            )
            if df is None or df.empty:
                return []
            return df.to_dict("records")
        except Exception as e:
            logger.error("Tushare daily_basic 查询异常 [%s]: %s", ts_code, e)
            return []

    def get_financial_indicator(self, ts_code: str, start: str, end: str) -> list[dict]:
        """获取财务指标（ROE、ROA、毛利率等）。

        关键：使用 f_ann_date（实际公告日）而非 end_date（报告期末日）
        作为可用日期，避免前视偏差。
        """
        pro = self._get_pro()
        if pro is None:
            return []
        try:
            df = pro.fina_indicator(
                ts_code=ts_code,
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                fields="ts_code,ann_date,end_date,roe,roe_dt,roa,"
                       "grossprofit_margin,netprofit_margin,debt_to_assets,"
                       "current_ratio,quick_ratio,ocf_to_revenue"
            )
            if df is None or df.empty:
                return []
            return df.to_dict("records")
        except Exception as e:
            logger.error("Tushare fina_indicator 查询异常 [%s]: %s", ts_code, e)
            return []

    def get_income_statement(self, ts_code: str, start: str, end: str) -> list[dict]:
        """获取利润表（营业收入、净利润等）。"""
        pro = self._get_pro()
        if pro is None:
            return []
        try:
            df = pro.income(
                ts_code=ts_code,
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                fields="ts_code,ann_date,end_date,report_type,"
                       "total_revenue,revenue,oper_cost,n_income,basic_eps"
            )
            if df is None or df.empty:
                return []
            return df.to_dict("records")
        except Exception as e:
            logger.error("Tushare income 查询异常 [%s]: %s", ts_code, e)
            return []

    def get_balance_sheet(self, ts_code: str, start: str, end: str) -> list[dict]:
        """获取资产负债表（总资产、总负债、股东权益等）。"""
        pro = self._get_pro()
        if pro is None:
            return []
        try:
            df = pro.balancesheet(
                ts_code=ts_code,
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                fields="ts_code,ann_date,end_date,report_type,"
                       "total_assets,total_liab,total_hldr_eqy_inc_min_int"
            )
            if df is None or df.empty:
                return []
            return df.to_dict("records")
        except Exception as e:
            logger.error("Tushare balancesheet 查询异常 [%s]: %s", ts_code, e)
            return []


# ---------------------------------------------------------------------------
# 统一数据获取接口
# ---------------------------------------------------------------------------

class AShareFetcher:
    """统一 A 股数据获取：BaoStock K线 + Tushare 财务 → 标准 Bar/FactorRow。

    用法:
        fetcher = AShareFetcher(tushare_token="xxx")
        bars = fetcher.fetch_kline(["sh.600000", "sz.000001"], "2020-01-01", "2025-12-31")
    """

    def __init__(self, tushare_token: str = "", kline_source: str = "baostock"):
        self.baostock = BaoStockFetcher()
        self.tushare = TushareFetcher(tushare_token) if tushare_token else None
        self.kline_source = kline_source  # "baostock" | "tushare" | "synthetic"

    def fetch_kline(
        self, codes: list[str], start: str, end: str,
        adjustment: str = "forward", frequency: str = "d",
    ) -> dict[str, list[Bar]]:
        """批量获取 K 线数据。

        Returns:
            {code: [Bar, ...]} 字典，每个 code 对应其 Bar 列表
        """
        result: dict[str, list[Bar]] = {}
        for code in codes:
            bars = self.baostock.get_kline(code, start, end, adjustment, frequency)
            if bars:
                result[code] = bars
            else:
                logger.warning("无法获取 K 线: %s，跳过", code)
        return result

    def fetch_fundamental(self, ts_codes: list[str], start: str, end: str) -> dict[str, dict]:
        """获取财务数据。

        Returns:
            {ts_code: {"daily_basic": [...], "fina_indicator": [...], ...}}
        """
        if self.tushare is None:
            logger.warning("Tushare 未配置，跳过财务数据获取")
            return {}
        result: dict[str, dict] = {}
        for code in ts_codes:
            result[code] = {
                "daily_basic": self.tushare.get_daily_basic(code, start, end),
                "fina_indicator": self.tushare.get_financial_indicator(code, start, end),
            }
        return result
