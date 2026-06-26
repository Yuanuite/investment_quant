"""导入 stock_daily.parquet → data/raw/*.jsonl (Bar 格式).

用法:
    python scripts/import_parquet.py                          # 全部股票，后复权
    python scripts/import_parquet.py --top 500                # 前500只，后复权
    python scripts/import_parquet.py --adjustment none        # 不复权（原始价）
    python scripts/import_parquet.py --start 2020-01-01 --top 200
"""
from __future__ import annotations
import sys, argparse, logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sop.schemas import Bar, write_jsonl

logger = logging.getLogger("import_parquet")


def calc_backward_adjusted(close: np.ndarray, pct_chg: np.ndarray) -> np.ndarray:
    """利用 pct_chg 从最新日期向前倒推，计算后复权价。

    公式（从后往前）：
        adj[-1] = close[-1]
        adj[i]  = adj[i+1] / (1 + pct_chg[i+1] / 100)

    pct_chg 是交易所基于已调整 pre_close 计算的真实涨跌幅，
    因此反推出的后复权价格序列完全消除了分红/送转导致的跳空。

    Args:
        close: 不复权收盘价数组（升序，旧→新）。
        pct_chg: 涨跌幅数组（百分比，如 +2.93 表示涨 2.93%）。

    Returns:
        与输入等长的后复权价格数组。
    """
    n = len(close)
    adj = np.zeros(n)
    adj[-1] = close[-1]

    # NaN → 0（停牌日涨跌幅为 0）
    pct = np.nan_to_num(pct_chg, nan=0.0)

    for i in range(n - 2, -1, -1):
        adj[i] = adj[i + 1] / (1.0 + pct[i + 1] / 100.0)

    return adj


# ---------------------------------------------------------------------------
# Main import logic
# ---------------------------------------------------------------------------

def import_parquet(
    parquet_path: str,
    out_dir: str,
    start_date: str = "2019-01-01",
    min_avg_amount: float = 0,
    top_n: int = 0,
    exclude_bj: bool = True,
    adjustment: str = "backward",
) -> int:
    """导入 parquet 数据并写入 JSONL。

    Args:
        parquet_path: Parquet 文件路径。
        out_dir: 输出目录（JSONL 文件写入位置）。
        start_date: 数据起始日期。
        min_avg_amount: 最低日均成交额（元），0=不过滤。
        top_n: 取日均成交额最高的前 N 只，0=全部。
        exclude_bj: 排除北交所。
        adjustment: "backward"（后复权，推荐）| "none"（不复权原始价）。
    """
    logger.info("读取 %s ...", parquet_path)
    df = pd.read_parquet(parquet_path)
    logger.info("%d 行, %d 只股票", len(df), df["ts_code"].nunique())

    # 过滤日期范围
    if start_date:
        df = df[df["trade_date"] >= start_date.replace("-", "")]
        logger.info("过滤起始日期后: %d 行", len(df))

    # 过滤北交所
    if exclude_bj:
        df = df[~df["ts_code"].str.endswith(".BJ")]
        logger.info("排除北交所后: %d 行, %d 只", len(df), df["ts_code"].nunique())

    # 按流动性排序
    if min_avg_amount > 0 or top_n > 0:
        avg_amount = df.groupby("ts_code")["amount"].mean().sort_values(ascending=False)
        if min_avg_amount > 0:
            qualified = avg_amount[avg_amount >= min_avg_amount].index.tolist()
            df = df[df["ts_code"].isin(qualified)]
            logger.info("流动性过滤 (日均成交额>%.0f): %d 行, %d 只",
                        min_avg_amount, len(df), df["ts_code"].nunique())
        if top_n > 0:
            selected = avg_amount.head(top_n).index.tolist()
            df = df[df["ts_code"].isin(selected)]
            logger.info("Top %d 只: %d 行", top_n, len(df))

    # 写入 JSONL
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    symbols = df["ts_code"].unique()
    written = 0
    for code in sorted(symbols):
        stock_df = df[df["ts_code"] == code].sort_values("trade_date").copy()

        # 后复权价格计算
        if adjustment == "backward":
            adj = calc_backward_adjusted(
                stock_df["close"].values,
                stock_df["pct_chg"].values,
            )
            stock_df["adj_close"] = adj
            close_col = "adj_close"
        else:
            close_col = "close"

        bars = []
        for _, row in stock_df.iterrows():
            ts = datetime.strptime(row["trade_date"], "%Y%m%d").strftime("%Y-%m-%dT00:00:00")
            bars.append(Bar(
                symbol=code,
                timestamp=ts,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row[close_col]),
                volume=float(row["vol"]),
                amount=float(row["amount"]) if "amount" in row and not pd.isna(row["amount"]) else 0.0,
            ))

        fname = code.replace(".", "_")
        write_jsonl(str(out_path / f"{fname}.jsonl"), bars)
        written += 1

        if written % 100 == 0:
            logger.info("  进度: %d/%d", written, len(symbols))

    logger.info("完成: %d 只股票 → %s (复权=%s)", written, out_dir, adjustment)
    return written


def main():
    parser = argparse.ArgumentParser(description="导入 stock_daily.parquet")
    parser.add_argument("--parquet", default="stock_daily.parquet", help="Parquet 文件路径")
    parser.add_argument("--out-dir", default="data/raw", help="输出目录")
    parser.add_argument("--start", default="2020-01-01", help="数据起始日期")
    parser.add_argument("--min-volume", type=float, default=0,
                        help="最低日均成交额（元），0=不过滤")
    parser.add_argument("--top", type=int, default=0,
                        help="取日均成交额最高的前 N 只，0=全部")
    parser.add_argument("--keep-bj", action="store_true", help="保留北交所")
    parser.add_argument("--adjustment", default="backward",
                        choices=["backward", "none"],
                        help="复权方式: backward=后复权(推荐), none=不复权")
    args = parser.parse_args()

    import_parquet(
        parquet_path=args.parquet,
        out_dir=args.out_dir,
        start_date=args.start,
        min_avg_amount=args.min_volume,
        top_n=args.top,
        exclude_bj=not args.keep_bj,
        adjustment=args.adjustment,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
