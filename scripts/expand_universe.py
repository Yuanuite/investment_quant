"""Expand A-share stock universe for backtesting.

Fetches constituent stocks of a major index from baostock, downloads K-line
data for each constituent (with forward adjustment), and updates config.yaml
with the expanded symbol list.

Usage:
    python scripts/expand_universe.py
    python scripts/expand_universe.py --index sh.000300 --top 100 --start 2020-01-01
"""
from __future__ import annotations
import sys, argparse, json, logging, re, time
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_fetcher import BaoStockFetcher
from sop.config import ROOT
from sop.schemas import write_jsonl

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("expand_universe")


# ── index code → baostock query function ──────────────────────────────
_INDEX_QUERY_MAP: dict[str, str] = {
    "sh.000905": "zz500",    # CSI 500
    "sh.000300": "hs300",    # CSI 300
    "sh.000016": "sz50",     # SSE 50
}


def get_constituents(index_code: str, top: int,
                     filter_st: bool = True,
                     filter_star: bool = True) -> List[str]:
    """Get index constituent stocks from baostock.

    Uses the dedicated baostock query functions (``query_zz500_stocks``,
    ``query_hs300_stocks``, ``query_sz50_stocks``) to fetch the constituent
    list, then applies optional filtering to exclude ST/\ *ST stocks and
    STAR Market stocks (sh.688*).

    Args:
        index_code: BaoStock index code, e.g. ``"sh.000905"`` for CSI 500.
        top: Maximum number of stocks to return after filtering.
        filter_st: If ``True``, exclude stocks whose name contains ``"ST"``
            or ``"*ST"``.
        filter_star: If ``True``, exclude stocks with code starting with
            ``"sh.688"`` (STAR Market).

    Returns:
        Filtered list of stock codes, at most ``top`` entries.
    """
    import baostock as bs

    suffix = _INDEX_QUERY_MAP.get(index_code)
    if suffix is None:
        logger.error("Unsupported index code: %s (supported: %s)",
                     index_code, ", ".join(sorted(_INDEX_QUERY_MAP)))
        return []

    query_fn = getattr(bs, f"query_{suffix}_stocks", None)
    if query_fn is None:
        logger.error("Baostock has no query function for index %s", index_code)
        return []

    lg = bs.login()
    if lg.error_code != "0":
        logger.error("BaoStock login failed: %s %s", lg.error_code, lg.error_msg)
        return []

    try:
        rs = query_fn()
        if rs.error_code != "0":
            logger.error("query_%s_stocks failed: %s", suffix, rs.error_msg)
            return []

        codes: List[str] = []
        while rs.next():
            row = rs.get_row_data()
            code = row[1]   # field index 1 = stock code
            name = row[2] if len(row) > 2 else ""  # field index 2 = stock name

            if filter_star and code.startswith("sh.688"):
                continue
            if filter_st and ("ST" in name or "*ST" in name):
                logger.debug("Skipping ST stock: %s (%s)", code, name)
                continue

            codes.append(code)
            if len(codes) >= top:
                break

        return codes
    except Exception as e:
        logger.error("Error getting index constituents: %s", e)
        return []
    finally:
        bs.logout()


def update_config_yaml(symbols: List[str]) -> None:
    """Update ``config.yaml``'s ``data.symbols`` field with the fetched list.

    Uses a simple regex to replace the ``symbols: [...]`` line under the
    ``data:`` YAML section.  No external YAML library required.

    Args:
        symbols: Stock codes to persist in the config file.
    """
    cfg_path = ROOT / "config.yaml"
    if not cfg_path.exists():
        logger.warning("config.yaml not found at %s", cfg_path)
        return

    content = cfg_path.read_text(encoding="utf-8")
    sym_str = ", ".join(json.dumps(s) for s in symbols)

    new_content, n = re.subn(
        r'(^\s{2}symbols:\s*)\[[^\]]*\]',
        rf'\1[{sym_str}]',
        content,
        count=1,
        flags=re.MULTILINE,
    )
    if n == 0:
        # Fallback for empty-bracket notation
        new_content, n = re.subn(
            r'(^\s{2}symbols:\s*)\[\]',
            rf'\1[{sym_str}]',
            content,
            count=1,
            flags=re.MULTILINE,
        )
    if n == 0:
        logger.warning("Could not locate 'symbols:' line in config.yaml; config left unchanged")
        return

    cfg_path.write_text(new_content, encoding="utf-8")
    logger.info("Config updated: %d symbols written to data.symbols", len(symbols))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expand A-share stock universe for backtesting",
    )
    parser.add_argument("--index", default="sh.000905",
                        help="BaoStock index code (default: sh.000905 for CSI 500)")
    parser.add_argument("--start", default="2018-01-01",
                        help="Start date YYYY-MM-DD (default: 2018-01-01)")
    parser.add_argument("--end", default="2025-06-30",
                        help="End date YYYY-MM-DD (default: 2025-06-30)")
    parser.add_argument("--top", default=50, type=int,
                        help="Max number of stocks to fetch (default: 50)")
    parser.add_argument("--source", default="baostock",
                        choices=["baostock"],
                        help="Data source (default: baostock)")
    parser.add_argument("--delay", default=0.5, type=float,
                        help="Seconds between API calls for rate limiting (default: 0.5)")
    args = parser.parse_args()

    # 1. Get constituent list from baostock
    logger.info("Querying constituents for %s (top %d)...", args.index, args.top)
    codes = get_constituents(args.index, args.top)
    if not codes:
        logger.error("No constituents obtained. Aborting.")
        sys.exit(1)
    logger.info("Got %d constituents after filtering", len(codes))

    # 2. Fetch K-line for each constituent (forward-adjusted)
    fetcher = BaoStockFetcher()
    out_dir = ROOT / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    fetched: List[str] = []
    n_total = len(codes)

    for i, code in enumerate(codes, start=1):
        bars = fetcher.get_kline(code, args.start, args.end, adjustment="forward")
        if not bars:
            logger.warning("fetching %d/%d: %s (0 bars, skipped)", i, n_total, code)
            time.sleep(args.delay)
            continue

        # Save to data/raw/{symbol}.jsonl
        fname = code.replace(".", "_")
        fpath = out_dir / f"{fname}.jsonl"
        write_jsonl(str(fpath), bars)

        logger.info("fetching %d/%d: %s (%d bars)", i, n_total, code, len(bars))
        fetched.append(code)
        time.sleep(args.delay)

    # 3. Update config.yaml with successfully fetched symbols
    if fetched:
        update_config_yaml(fetched)
        logger.info("Completed: %d/%d stocks fetched, config updated", len(fetched), n_total)
    else:
        logger.error("No stocks fetched successfully; config unchanged.")
        sys.exit(1)


if __name__ == "__main__":
    main()
