"""Step 1c: 分红数据获取。baostock 分红（主力）→ DividendInfo JSONL。

用法:
    python scripts/01c_fetch_dividend.py --symbols sh.600000,sz.000001 --start-year 2020 --end-year 2024
"""
from __future__ import annotations
import sys, time, logging
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sop.dividend import DividendInfo
from sop.schemas import write_jsonl

logger = logging.getLogger("01c_dividend")


def _parse_float(val: str) -> float:
    """Parse a baostock field to float, returning 0.0 on empty/invalid input."""
    if not val or val.strip() == "":
        return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def _parse_dividend_row(code: str, row: list[str], fields: list[str]) -> DividendInfo:
    """Convert a baostock dividend result row into a DividendInfo dataclass.

    Fields order from baostock:
      code, dividPreNoticeDate, dividAgmPumDate, dividPlanAnnounceDate,
      dividPlanDate, dividRegistDate, dividOperateDate, dividPayDate,
      dividStockMarketDate, dividCashPsBeforeTax, dividCashPsAfterTax,
      dividStocksPs, dividCashStock, dividReserveToStockPs
    """
    return DividendInfo(
        symbol=code,
        announce_date=row[3] if len(row) > 3 and row[3] else "",
        agm_date=row[2] if len(row) > 2 and row[2] else "",
        regist_date=row[5] if len(row) > 5 and row[5] else "",
        ex_date=row[6] if len(row) > 6 and row[6] else "",
        pay_date=row[7] if len(row) > 7 and row[7] else "",
        cash_bt=_parse_float(row[9] if len(row) > 9 else ""),
        cash_at=_parse_float(row[10] if len(row) > 10 else ""),
        stocks_ps=_parse_float(row[11] if len(row) > 11 else ""),
        reserve_ps=_parse_float(row[13] if len(row) > 13 else ""),
        desc=row[12] if len(row) > 12 and row[12] else "",
    )


def fetch_all_dividends(codes: list[str], start_year: int, end_year: int,
                        delay: float = 0.5) -> dict[str, list[DividendInfo]]:
    """Single login, fetch dividends for all stocks across all years.

    Returns: {code: [DividendInfo, ...]}
    """
    import baostock as bs
    bs.login()
    result: dict[str, list[DividendInfo]] = {}
    try:
        for idx, code in enumerate(codes):
            logger.info("[%d/%d] %s ...", idx + 1, len(codes), code)
            rows = _fetch_one_stock(bs, code, start_year, end_year)
            if not rows:
                logger.warning("  首次拉取为空，重试 %s ...", code)
                time.sleep(1.0)
                rows = _fetch_one_stock(bs, code, start_year, end_year)
            result[code] = rows
            logger.info("  %s: %d 条分红记录 (最近: %s)",
                        code, len(rows), rows[-1].ex_date if rows else "N/A")
            if idx < len(codes) - 1:
                time.sleep(delay)
    finally:
        bs.logout()
    return result


def _fetch_one_stock(bs, code: str, start_year: int, end_year: int) -> list[DividendInfo]:
    """Fetch dividend data for a single stock across all requested years."""
    rows: list[DividendInfo] = []
    for year in range(start_year, end_year + 1):
        try:
            rs = bs.query_dividend_data(code, year=year, yearType="report")
            if rs is None:
                continue
            # Capture fields list for debugging if needed
            fields = getattr(rs, "fields", [])
            while rs.next():
                row_data = rs.get_row_data()
                div = _parse_dividend_row(code, row_data, fields)
                # Skip empty records (no actual dividend)
                if div.cash_bt == 0.0 and div.stocks_ps == 0.0 and div.reserve_ps == 0.0:
                    continue
                rows.append(div)
        except Exception as e:
            err = str(e)[:80]
            if "Connection" in err or "Broken" in err or "reset" in err:
                logger.debug("%s %d: connection issue, retrying once", code, year)
                time.sleep(0.5)
                try:
                    rs = bs.query_dividend_data(code, year=year, yearType="report")
                    if rs is not None:
                        fields = getattr(rs, "fields", [])
                        while rs.next():
                            row_data = rs.get_row_data()
                            div = _parse_dividend_row(code, row_data, fields)
                            if div.cash_bt == 0.0 and div.stocks_ps == 0.0 and div.reserve_ps == 0.0:
                                continue
                            rows.append(div)
                except Exception:
                    pass
            else:
                logger.debug("%s %d: %s", code, year, e)
    # Deduplicate by ex_date (same dividend may appear across adjacent years)
    seen: set[str] = set()
    unique: list[DividendInfo] = []
    for d in rows:
        key = d.ex_date or d.announce_date
        if key not in seen:
            seen.add(key)
            unique.append(d)
    unique.sort(key=lambda d: d.ex_date or d.announce_date)
    return unique


def main():
    import argparse
    parser = argparse.ArgumentParser(description="分红数据获取 (baostock)")
    parser.add_argument("--symbols", default="", help="逗号分隔的 baostock 代码")
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--delay", type=float, default=0.3, help="股票间延时(秒)")
    args = parser.parse_args()

    if args.symbols:
        codes = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        codes = ["sh.600000", "sh.600036", "sh.600519", "sh.600887",
                  "sz.000001", "sz.000333", "sz.000858", "sz.002415"]

    # Fetch dividends
    all_data = fetch_all_dividends(codes, args.start_year, args.end_year, args.delay)

    # Write JSONL per stock
    out_dir = Path("data/raw/dividend")
    out_dir.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    stocks_with_data = 0

    for code in codes:
        rows = all_data.get(code, [])
        if not rows:
            logger.warning("  %s: 无分红数据，跳过", code)
            continue

        fname = code.replace(".", "_")
        write_jsonl(str(out_dir / f"{fname}.jsonl"), rows)
        total_rows += len(rows)
        stocks_with_data += 1

    logger.info("Done: %d/%d stocks, %d total rows -> %s",
                stocks_with_data, len(codes), total_rows, out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
