"""Step 1b: 基本面数据获取。baostock 财报（主力）→ FundamentalRow JSONL。

用法:
    python scripts/01b_fetch_fundamental.py --symbols sh.600000,sz.000001 --start-year 2020 --end-year 2024
    python scripts/01b_fetch_fundamental.py --all-csi500 --top 30   # 自动拉 CSI 500 前 30 只
"""
from __future__ import annotations
import sys, time, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sop.schemas import FundamentalRow, write_jsonl

logger = logging.getLogger("01b_fundamental")


def _get_csi500_stocks(top: int = 50) -> list[str]:
    """从 baostock 获取 CSI 500 成分股列表（baostock 格式）。"""
    import baostock as bs
    bs.login()
    try:
        rs = bs.query_zz500_stocks()
        codes = []
        while rs.next():
            row = rs.get_row_data()
            # row: [update_date, code, name]
            code = row[1] if len(row) > 1 else row[0]
            name = row[2] if len(row) > 2 else ""
            if "688" not in code and "ST" not in name:
                codes.append(code)
        return codes[:top]
    finally:
        bs.logout()


def fetch_all_financials(codes: list[str], start_year: int, end_year: int,
                         delay: float = 0.5) -> dict[str, list[dict]]:
    """一次登录，批量拉取所有股票的财报数据。失败自动重试一次。

    Returns: {code: [{pubDate, statDate, roe, np_margin, yoy_profit, yoy_revenue}, ...]}
    """
    import baostock as bs
    bs.login()
    result: dict[str, list[dict]] = {}
    try:
        for idx, code in enumerate(codes):
            logger.info("[%d/%d] %s ...", idx + 1, len(codes), code)
            rows = _fetch_one_stock(bs, code, start_year, end_year)
            if not rows:
                logger.warning("  首次拉取为空，重试 %s ...", code)
                time.sleep(1.0)
                rows = _fetch_one_stock(bs, code, start_year, end_year)
            result[code] = rows
            n = len(rows)
            years_span = f"{rows[0]['statDate']}~{rows[-1]['statDate']}" if rows else "N/A"
            logger.info("  %s: %d 期 (%s)", code, n, years_span)
            if idx < len(codes) - 1:
                time.sleep(delay)
    finally:
        bs.logout()
    return result


def _fetch_one_stock(bs, code: str, start_year: int, end_year: int) -> list[dict]:
    """拉取单只股票所有季度的 profit + growth 数据。"""
    rows = []
    for year in range(start_year, end_year + 1):
        for q in range(1, 5):
            try:
                rs_p = bs.query_profit_data(code, year=year, quarter=q)
                rs_g = bs.query_growth_data(code, year=year, quarter=q)
                profit_row = None
                while rs_p.next():
                    profit_row = rs_p.get_row_data()
                growth_row = None
                while rs_g.next():
                    growth_row = rs_g.get_row_data()
                if profit_row is None:
                    continue
                pub_date = profit_row[1]
                stat_date = profit_row[2]
                roe = float(profit_row[3]) if profit_row[3] else 0.0
                np_margin = float(profit_row[4]) if profit_row[4] else 0.0
                yoy_profit = float(growth_row[3]) if growth_row and growth_row[3] else 0.0
                yoy_revenue = float(growth_row[4]) if growth_row and growth_row[4] else 0.0
                rows.append({
                    "pubDate": pub_date, "statDate": stat_date,
                    "roe": roe, "np_margin": np_margin,
                    "yoy_profit": yoy_profit, "yoy_revenue": yoy_revenue,
                })
            except Exception as e:
                err = str(e)[:80]
                if "Connection" in err or "Broken" in err or "reset" in err:
                    logger.debug("%s Q%d/%d: connection issue, retrying once", code, q, year)
                    time.sleep(0.5)
                    try:
                        rs_p = bs.query_profit_data(code, year=year, quarter=q)
                        rs_g = bs.query_growth_data(code, year=year, quarter=q)
                        profit_row2 = None
                        while rs_p.next():
                            profit_row2 = rs_p.get_row_data()
                        growth_row2 = None
                        while rs_g.next():
                            growth_row2 = rs_g.get_row_data()
                        if profit_row2:
                            pub_date = profit_row2[1]
                            stat_date = profit_row2[2]
                            roe = float(profit_row2[3]) if profit_row2[3] else 0.0
                            np_margin = float(profit_row2[4]) if profit_row2[4] else 0.0
                            yoy_profit = float(growth_row2[3]) if growth_row2 and growth_row2[3] else 0.0
                            yoy_revenue = float(growth_row2[4]) if growth_row2 and growth_row2[4] else 0.0
                            rows.append({
                                "pubDate": pub_date, "statDate": stat_date,
                                "roe": roe, "np_margin": np_margin,
                                "yoy_profit": yoy_profit, "yoy_revenue": yoy_revenue,
                            })
                    except Exception:
                        pass
                else:
                    logger.debug("%s Q%d/%d: %s", code, q, year, e)
    rows.sort(key=lambda r: r["pubDate"])
    return rows


def main():
    import argparse
    parser = argparse.ArgumentParser(description="基本面数据获取 (baostock)")
    parser.add_argument("--symbols", default="", help="逗号分隔的 baostock 代码")
    parser.add_argument("--all-csi500", action="store_true", help="拉取 CSI 500 成分股")
    parser.add_argument("--top", type=int, default=30, help="CSI 500 取前 N 只")
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--delay", type=float, default=0.5, help="股票间延时(秒)")
    parser.add_argument("--with-valuation", action="store_true", help="同时拉 Tushare 估值（注意限流）")
    parser.add_argument("--token", default="f2763c20f90f93049306cf7beb6517f22f4494e82f4bb679e33dfbc3")
    args = parser.parse_args()

    if args.all_csi500:
        logger.info("获取 CSI 500 成分股...")
        codes = _get_csi500_stocks(args.top)
        logger.info("共 %d 只成分股（取前 %d）", len(codes), args.top)
    elif args.symbols:
        codes = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        codes = ["sh.600000", "sh.600036", "sh.600519", "sh.600887",
                  "sz.000001", "sz.000333", "sz.000858", "sz.002415"]

    # 拉取财报
    all_data = fetch_all_financials(codes, args.start_year, args.end_year, args.delay)

    # 可选 Tushare 估值
    valuation_data: dict[str, dict] = {}
    if args.with_valuation:
        for code in codes:
            if code not in all_data or not all_data[code]:
                continue
            ts_code = _baostock_to_tushare(code)
            val = _fetch_tushare_valuation(ts_code, f"{args.start_year}0101",
                                           f"{args.end_year + 1}0101", args.token)
            if val:
                valuation_data[code] = val
                time.sleep(0.5)

    # 写入 JSONL
    out_dir = Path("data/raw/fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    stocks_with_data = 0

    for code in codes:
        rows = all_data.get(code, [])
        if not rows:
            logger.warning("  %s: 无数据，跳过", code)
            continue

        # 合并估值
        if code in valuation_data:
            _merge_valuation(rows, valuation_data[code])

        frows = []
        for m in rows:
            frows.append(FundamentalRow(
                symbol=code,
                timestamp=m["pubDate"],
                report_period=m["statDate"],
                roe=m.get("roe", 0.0),
                pe_ttm=m.get("pe_ttm", 0.0),
                pb=m.get("pb", 0.0),
                net_margin=m.get("np_margin", 0.0),
                profit_yoy=m.get("yoy_profit", 0.0),
                revenue_yoy=m.get("yoy_revenue", 0.0),
                total_mv=m.get("total_mv", 0.0),
            ))

        fname = code.replace(".", "_")
        write_jsonl(str(out_dir / f"{fname}.jsonl"), frows)
        total_rows += len(frows)
        stocks_with_data += 1

    logger.info("Done: %d/%d stocks, %d total rows → %s",
                stocks_with_data, len(codes), total_rows, out_dir)


def _baostock_to_tushare(code: str) -> str:
    ex, num = code.split(".")
    return f"{num}.{ex.upper()}"


def _fetch_tushare_valuation(ts_code: str, start: str, end: str, token: str) -> dict[str, dict]:
    try:
        import tushare as ts
        ts.set_token(token)
        pro = ts.pro_api()
        df = pro.daily_basic(ts_code=ts_code, start_date=start, end_date=end,
                             fields="trade_date,pe_ttm,pb,total_mv")
        if df is None or df.empty:
            return {}
        result = {}
        for _, row in df.iterrows():
            result[row["trade_date"]] = {
                "pe_ttm": float(row["pe_ttm"]) if row["pe_ttm"] and row["pe_ttm"] > 0 else 0.0,
                "pb": float(row["pb"]) if row["pb"] and row["pb"] > 0 else 0.0,
                "total_mv": float(row["total_mv"]) if row["total_mv"] and row["total_mv"] > 0 else 0.0,
            }
        return result
    except Exception as e:
        logger.warning("Tushare 失败 [%s]: %s", ts_code, e)
        return {}


def _merge_valuation(rows: list[dict], valuation: dict[str, dict]) -> None:
    from bisect import bisect_right
    trade_dates = sorted(valuation.keys())
    for m in rows:
        pub = m["pubDate"]
        idx = bisect_right(trade_dates, pub) - 1
        if idx >= 0:
            v = valuation[trade_dates[idx]]
            m["pe_ttm"] = v["pe_ttm"]
            m["pb"] = v["pb"]
            m["total_mv"] = v["total_mv"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
