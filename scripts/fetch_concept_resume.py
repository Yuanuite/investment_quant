"""增量补全 concept_tags.parquet — 断点续传 + 批量写入.

用法:
    python scripts/fetch_concept_resume.py                    # 续传全部
    python scripts/fetch_concept_resume.py --batch-size 50    # 每 50 只写一次
    python scripts/fetch_concept_resume.py --max-stocks 300   # 只处理 300 只
"""
from __future__ import annotations
import sys, argparse, logging, time, json, urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("fetch_concept_resume")

TAGS_PATH = Path("data/concept_tags.parquet")
SW_PATH = Path("data/sw_industry.parquet")

TECH_INDUSTRIES = [
    "半导体", "元器件", "通信设备", "软件服务", "IT设备",
    "互联网", "电脑设备", "电子制造", "光学光电", "电信运营",
    "电器仪表", "机械基件",
]


def load_existing() -> tuple[pd.DataFrame, set[str]]:
    """加载已有的概念标签数据。"""
    if TAGS_PATH.exists():
        df = pd.read_parquet(TAGS_PATH)
        done = set(df["ts_code"].unique())
        logger.info("已有数据: %d 行, %d 只股票, %d 个板块", len(df), len(done), df["board_name"].nunique())
        return df, done
    return pd.DataFrame(), set()


def load_todo() -> list[str]:
    """加载待处理标的列表（申万技术行业中未在 concept_tags 中的）。"""
    if not SW_PATH.exists():
        logger.error("sw_industry.parquet 不存在，请先运行 fetch_industry.py --source tushare")
        return []

    sw = pd.read_parquet(SW_PATH)
    tech = sw[sw["industry"].isin(TECH_INDUSTRIES)]["ts_code"].tolist()
    _, done = load_existing()
    todo = sorted(set(tech) - done)
    logger.info("待处理: %d / 技术行业总数: %d", len(todo), len(tech))
    return todo


def fetch_one(ts_code: str) -> list[dict] | None:
    """用 emweb API 获取单只股票的概念标签。返回标签列表或 None。"""
    code, mkt = ts_code.split(".")
    emweb_code = f"{mkt}{code}"
    url = (
        "https://emweb.securities.eastmoney.com/PC_HSF10/"
        f"CoreConception/PageAjax?code={emweb_code}"
    )
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://emweb.securities.eastmoney.com/",
    })

    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
    except Exception:
        return None

    ssbk = []
    if isinstance(data, dict):
        ssbk = data.get("ssbk", [])
    elif isinstance(data, list) and data:
        ssbk = data[0].get("ssbk", [])

    if not ssbk:
        return None

    return [
        {
            "ts_code": ts_code,
            "board_code": tag.get("BOARD_CODE", ""),
            "board_name": tag.get("BOARD_NAME", ""),
            "board_rank": tag.get("BOARD_RANK", 0),
            "is_precise": tag.get("IS_PRECISE", ""),
        }
        for tag in ssbk
    ]


def save_append(existing_df: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    """追加写入 parquet。"""
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined.to_parquet(TAGS_PATH, index=False)
    return combined


def main():
    parser = argparse.ArgumentParser(description="增量补全概念标签")
    parser.add_argument("--batch-size", type=int, default=100, help="每批写入的股票数")
    parser.add_argument("--max-stocks", type=int, default=0, help="最多处理 N 只（0=全部）")
    parser.add_argument("--delay", type=float, default=0.03, help="请求间隔（秒）")
    args = parser.parse_args()

    existing_df, done = load_existing()
    todo = load_todo()

    if not todo:
        logger.info("没有需要补全的标的，数据已完整。")
        return

    if args.max_stocks > 0:
        todo = todo[:args.max_stocks]

    buffer: list[dict] = []
    n_ok, n_fail, n_empty = 0, 0, 0
    n_total = len(todo)

    logger.info("开始补全: %d 只标的, 批量大小=%d, 延迟=%.2fs", n_total, args.batch_size, args.delay)

    for i, ts_code in enumerate(todo):
        tags = fetch_one(ts_code)

        if tags is None:
            n_fail += 1
        elif len(tags) == 0:
            n_empty += 1
        else:
            buffer.extend(tags)
            n_ok += 1

        time.sleep(args.delay)

        # 分批写入
        if (i + 1) % args.batch_size == 0:
            if buffer:
                save_append(existing_df, buffer)
                existing_df = pd.read_parquet(TAGS_PATH)  # 重新加载以保持一致性
                buffer = []
            logger.info(
                "  %d/%d | ok=%d fail=%d empty=%d | 总标签=%d",
                i + 1, n_total, n_ok, n_fail, n_empty,
                len(existing_df) + len(buffer),
            )

    # 写入剩余
    if buffer:
        existing_df = save_append(existing_df, buffer)

    logger.info(
        "完成: ok=%d fail=%d empty=%d | 总计 %d 行, %d 只股票, %d 个板块",
        n_ok, n_fail, n_empty,
        len(existing_df), existing_df["ts_code"].nunique(), existing_df["board_name"].nunique(),
    )
    logger.info("文件: %s", TAGS_PATH.resolve())


if __name__ == "__main__":
    main()
