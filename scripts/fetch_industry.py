"""抓取行业分类数据 → data/industry_*.parquet.

数据源:
  - Tushare stock_basic → 申万一级/二级行业
  - BaoStock query_stock_industry → 证监会行业（交叉参考）
  - 手动概念板块映射 → 半导体/芯片/AI 等主题

用法:
    python scripts/fetch_industry.py                  # 全部抓取
    python scripts/fetch_industry.py --source tushare # 仅 Tushare 申万
    python scripts/fetch_industry.py --source baostock # 仅 BaoStock 证监会
"""
from __future__ import annotations
import sys, argparse, logging, time
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sop.config import cfg

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("fetch_industry")

OUT_DIR = Path("data")
PARQUET_INPUT = Path("stock_daily.parquet")


# ---------------------------------------------------------------------------
# 概念板块 → 标的映射（手动维护，数据来源：东方财富概念板块公开页面）
# 板块代码（BKxxxx）可从 https://quote.eastmoney.com/center/boardlist.html 查询
# ---------------------------------------------------------------------------
CONCEPT_BOARDS: dict[str, dict] = {
    "半导体": {
        "code": "BK1036",
        "description": "半导体设计/制造/封测全产业链",
        "keywords": ["半导体", "芯片设计", "晶圆代工", "封测", "EDA", "IP核"],
    },
    "芯片": {
        "code": "BK0914",
        "description": "芯片产业链（含设计/设备/材料）",
        "keywords": ["芯片", "集成电路", "IC设计", "光刻机", "硅片"],
    },
    "AI人工智能": {
        "code": "BK0800",
        "description": "人工智能（算法/算力/应用）",
        "keywords": ["AI", "人工智能", "大模型", "算力", "GPU", "NLP", "机器视觉"],
    },
    "5G通信": {
        "code": "BK0706",
        "description": "5G 通信设备与基础设施",
        "keywords": ["5G", "基站", "光模块", "通信设备", "光纤"],
    },
    "新能源车": {
        "code": "BK0900",
        "description": "新能源汽车产业链",
        "keywords": ["新能源车", "锂电池", "电驱", "充电桩", "整车"],
    },
    "光伏": {
        "code": "BK0478",
        "description": "光伏产业链（硅料/硅片/电池/组件）",
        "keywords": ["光伏", "硅料", "电池片", "组件", "逆变器"],
    },
    "消费电子": {
        "code": "BK0463",
        "description": "消费电子终端与零部件",
        "keywords": ["消费电子", "手机", "可穿戴", "VR", "结构件"],
    },
    "国防军工": {
        "code": "BK0436",
        "description": "国防军工（航空航天/船舶/兵器）",
        "keywords": ["军工", "航空航天", "导弹", "雷达", "卫星"],
    },
}


# ---------------------------------------------------------------------------
# 1. Tushare → 申万行业分类
# ---------------------------------------------------------------------------

def _ts_code_to_bs(ts_code: str) -> str:
    """Tushare 代码格式 → BaoStock 格式."""
    code, mkt = ts_code.split(".")
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(mkt, mkt.lower())
    return f"{prefix}.{code}"


def _bs_code_to_ts(bs_code: str) -> str:
    """BaoStock 代码格式 → Tushare 格式."""
    prefix, code = bs_code.split(".")
    mkt = {"sh": "SH", "sz": "SZ", "bj": "BJ"}.get(prefix, prefix.upper())
    return f"{code}.{mkt}"


def fetch_sw_industry_tushare(token: str) -> pd.DataFrame:
    """用 Tushare stock_basic 获取全市场申万行业分类。

    Returns:
        DataFrame[ts_code, name, industry, list_status, list_date]
    """
    import tushare as ts
    pro = ts.pro_api(token)

    logger.info("Tushare stock_basic: 获取全市场股票列表 & 申万行业...")
    fields = "ts_code,name,industry,list_status,list_date"
    df = pro.stock_basic(list_status="L", fields=fields)
    logger.info("  → %d 只上市股票", len(df))

    # 申万行业非空统计
    has_industry = df["industry"].notna() & (df["industry"] != "")
    logger.info("  → 有行业分类: %d / %d (%.1f%%)",
                has_industry.sum(), len(df), has_industry.sum() / len(df) * 100)

    # 行业分布
    industry_counts = df[has_industry]["industry"].value_counts()
    logger.info("  → %d 个一级行业", len(industry_counts))
    for ind, cnt in industry_counts.head(10).items():
        logger.info("    %s: %d", ind, cnt)

    return df


# ---------------------------------------------------------------------------
# 2. BaoStock → 证监会行业分类（交叉参考）
# ---------------------------------------------------------------------------

def fetch_industry_baostock(codes: list[str]) -> pd.DataFrame:
    """用 BaoStock query_stock_industry 获取证监会行业分类。

    Args:
        codes: Tushare 格式代码列表 (如 "000001.SZ")

    Returns:
        DataFrame[ts_code, industry_csrc]
    """
    import baostock as bs
    lg = bs.login()
    if lg.error_code != "0":
        logger.error("BaoStock 登录失败: %s", lg.error_msg)
        return pd.DataFrame()

    results = []
    for i, ts_code in enumerate(codes):
        try:
            bs_code = _ts_code_to_bs(ts_code)
            rs = bs.query_stock_industry(bs_code)
            if rs.error_code == "0":
                while rs.next():
                    row = rs.get_row_data()
                    # row = [update_date, code, code_name, industry]
                    results.append({
                        "ts_code": ts_code,
                        "industry_csrc": row[3] if len(row) > 3 else "",
                    })
        except Exception:
            pass

        if (i + 1) % 100 == 0:
            logger.info("  BaoStock: %d/%d", i + 1, len(codes))
        time.sleep(0.05)  # 限速：避免被封

    bs.logout()
    df = pd.DataFrame(results)
    logger.info("BaoStock: %d 只有效行业分类", len(df))
    return df


# ---------------------------------------------------------------------------
# 3. 概念板块（emweb 公开 API → 反向聚合）
# ---------------------------------------------------------------------------

def _ts_code_to_emweb(ts_code: str) -> str:
    """Tushare 代码 → emweb 代码格式。如 000001.SZ → SZ000001, 600519.SH → SH600519."""
    code, mkt = ts_code.split(".")
    return f"{mkt}{code}"


def _emweb_code_to_ts(emweb_code: str) -> str:
    """emweb 代码 → Tushare 代码。如 SZ000001 → 000001.SZ."""
    mkt = emweb_code[:2]
    code = emweb_code[2:]
    return f"{code}.{mkt}"


def fetch_concept_tags_emweb(codes: list[str], sample_size: int = 0) -> pd.DataFrame:
    """通过 emweb 公开 API 获取股票的概念板块标签。

    对每个股票调用 CoreConception/PageAjax 接口，
    从 ssbk 字段提取概念板块（BOARD_CODE + BOARD_NAME），
    反向聚合为 "板块 → 成分股列表" 的映射。

    Args:
        codes: Tushare 格式代码列表
        sample_size: 0=全部查询, >0=只查询前N只（用于快速探索）

    Returns:
        DataFrame[ts_code, board_code, board_name, board_rank, is_precise]
    """
    import urllib.request, json

    if sample_size > 0:
        codes = codes[:sample_size]

    rows = []
    n_total = len(codes)

    for i, ts_code in enumerate(codes):
        emweb_code = _ts_code_to_emweb(ts_code)
        url = (
            "https://emweb.securities.eastmoney.com/PC_HSF10/"
            f"CoreConception/PageAjax?code={emweb_code}"
        )
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://emweb.securities.eastmoney.com/",
        })

        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read())

            ssbk = (data or {}).get("ssbk", []) if isinstance(data, dict) else (
                data[0].get("ssbk", []) if isinstance(data, list) and data else []
            )

            for tag in ssbk:
                rows.append({
                    "ts_code": ts_code,
                    "board_code": tag.get("BOARD_CODE", ""),
                    "board_name": tag.get("BOARD_NAME", ""),
                    "board_rank": tag.get("BOARD_RANK", 0),
                    "is_precise": tag.get("IS_PRECISE", ""),
                })
        except Exception as e:
            logger.debug("  %s: %s", ts_code, e)
            continue

        if (i + 1) % 200 == 0:
            logger.info("  emweb: %d/%d (%d 条标签)", i + 1, n_total, len(rows))

        time.sleep(0.02)  # 50 req/s 上限，保留安全边际

    df = pd.DataFrame(rows)
    logger.info("emweb 概念标签: %d 条, %d 只股票, %d 个板块",
                len(df),
                df["ts_code"].nunique() if not df.empty else 0,
                df["board_name"].nunique() if not df.empty else 0)
    return df


def build_concept_board_map(tags_df: pd.DataFrame) -> dict[str, list[str]]:
    """从标签 DataFrame 反向聚合为板块 → 成分股映射。

    Args:
        tags_df: fetch_concept_tags_emweb 的输出

    Returns:
        {板块名: [ts_code, ...]}
    """
    if tags_df.empty:
        return {}
    return (
        tags_df.groupby("board_name")["ts_code"]
        .apply(lambda x: sorted(x.unique().tolist()))
        .to_dict()
    )


# ---------------------------------------------------------------------------
# 4. 合并 & 横向对比
# ---------------------------------------------------------------------------

# 申万行业 → 半导体/芯片/AI 相关标签（用于筛选概念板块查询范围）
TECH_INDUSTRIES = [
    "半导体", "元器件", "通信设备", "软件服务", "IT设备",
    "互联网", "电脑设备", "电子制造", "光学光电", "电信运营",
    "电器仪表", "机械基件",
]

def cross_reference(
    sw_df: pd.DataFrame,
    csrc_df: pd.DataFrame,
    concept_tags_df: pd.DataFrame,
) -> dict:
    """横向对比三种分类体系的覆盖情况。

    Returns:
        dict: 各维度的统计信息
    """
    stats = {}

    # 4a. 申万 vs 证监会 行业对应关系
    if not csrc_df.empty:
        merged = sw_df[["ts_code", "name", "industry"]].merge(
            csrc_df, on="ts_code", how="outer", indicator=True
        )
        both = (merged["_merge"] == "both").sum()
        sw_only = (merged["_merge"] == "left_only").sum()
        csrc_only = (merged["_merge"] == "right_only").sum()
        stats["industry_overlap"] = {
            "both": int(both),
            "sw_only": int(sw_only),
            "csrc_only": int(csrc_only),
        }
        logger.info("申万+证监会双覆盖: %d / 申万独有: %d / 证监会独有: %d",
                    both, sw_only, csrc_only)

    # 4b. 概念板块 vs 申万行业 交叉
    if not concept_tags_df.empty:
        concept_map = build_concept_board_map(concept_tags_df)
        sw_symbols = set(sw_df["ts_code"].tolist())
        stats["concept_sw_overlap"] = {}
        for label, codes in sorted(concept_map.items(), key=lambda x: -len(x[1])):
            concept_set = set(codes)
            overlap = concept_set & sw_symbols
            stats["concept_sw_overlap"][label] = {
                "total_concept": len(concept_set),
                "in_sw": len(overlap),
                "missing_from_sw": len(concept_set - sw_symbols),
            }

        # 4c. "半导体-芯片-AI" 联合标的（从概念标签聚合）
        target_keywords = ["半导体", "芯片", "AI", "人工智能", "5G", "算力"]
        semicon_ai: set[str] = set()
        for board_name, codes in concept_map.items():
            if any(kw in board_name for kw in target_keywords):
                semicon_ai |= set(codes)
        stats["semicon_ai_union"] = {
            "total": len(semicon_ai),
            "boards_matched": [
                b for b in concept_map
                if any(kw in b for kw in target_keywords)
            ],
        }
        logger.info("半导体/芯片/AI 相关概念板块: %d 个, 合并 %d 只标的",
                    len(stats["semicon_ai_union"]["boards_matched"]),
                    len(semicon_ai))

        # 4d. 这些标的在申万的行业分布
        sw_index = sw_df.set_index("ts_code")["industry"]
        semicon_sw_dist: dict[str, int] = {}
        for code in semicon_ai:
            if code in sw_index.index:
                ind = sw_index.loc[code]
                if isinstance(ind, pd.Series):
                    ind = ind.iloc[0]
                semicon_sw_dist[ind] = semicon_sw_dist.get(ind, 0) + 1
        stats["semicon_ai_by_sw_industry"] = dict(
            sorted(semicon_sw_dist.items(), key=lambda x: -x[1])
        )
    else:
        stats["semicon_ai_union"] = {"total": 0, "boards_matched": []}

    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="抓取行业分类数据")
    parser.add_argument("--source", default="all",
                        choices=["all", "tushare", "baostock", "concept"],
                        help="数据源选择")
    parser.add_argument("--concept-sample", type=int, default=0,
                        help="概念板块采样数: 0=全部相关行业标的, >0=只查前N只")
    args = parser.parse_args()

    # 读取 parquet 中的全部 ts_code 作为标的全集
    if PARQUET_INPUT.exists():
        logger.info("读取标的全集: %s", PARQUET_INPUT)
        all_codes = sorted(
            pd.read_parquet(PARQUET_INPUT, columns=["ts_code"])["ts_code"]
            .drop_duplicates().tolist()
        )
        logger.info("  → %d 只标的", len(all_codes))
    else:
        all_codes = []
        logger.warning("stock_daily.parquet 不存在，跳过标的发现")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Tushare 申万行业 ---
    sw_path = OUT_DIR / "sw_industry.parquet"
    if args.source in ("all", "tushare"):
        token = cfg.tushare_token
        if not token:
            logger.error("Tushare token 未配置，请在 config.yaml 设置 data.tushare_token")
        elif sw_path.exists():
            logger.info("申万行业数据已存在，跳过 Tushare 调用: %s", sw_path)
            sw_loaded = pd.read_parquet(sw_path)
        else:
            sw_loaded = fetch_sw_industry_tushare(token)
            sw_loaded.to_parquet(sw_path, index=False)
            logger.info("已保存: %s (%d 行)", sw_path, len(sw_loaded))
    else:
        sw_loaded = pd.read_parquet(sw_path) if sw_path.exists() else pd.DataFrame(
            columns=["ts_code", "name", "industry"]
        )

    # --- BaoStock 证监会行业 ---
    csrc_path = OUT_DIR / "csrc_industry.parquet"
    if args.source in ("all", "baostock"):
        if all_codes and not csrc_path.exists():
            csrc_df = fetch_industry_baostock(all_codes)
            if not csrc_df.empty:
                csrc_df.to_parquet(csrc_path, index=False)
                logger.info("已保存: %s (%d 行)", csrc_path, len(csrc_df))
            else:
                csrc_df = pd.DataFrame()
        else:
            csrc_df = pd.read_parquet(csrc_path) if csrc_path.exists() else pd.DataFrame()
    else:
        csrc_df = pd.read_parquet(csrc_path) if csrc_path.exists() else pd.DataFrame()

    # --- 概念板块：从申万技术行业筛选标的，用 emweb 获取概念标签 ---
    concept_tags_path = OUT_DIR / "concept_tags.parquet"
    if args.source in ("all", "concept"):
        logger.info("抓取概念板块标签...")

        # 确定查询范围：优先用申万行业筛选技术股
        if not sw_loaded.empty and "industry" in sw_loaded.columns:
            tech_stocks = sw_loaded[sw_loaded["industry"].isin(TECH_INDUSTRIES)][
                "ts_code"
            ].tolist()
            logger.info(
                "从申万 %d 个技术行业筛选出 %d 只标的",
                len(TECH_INDUSTRIES), len(tech_stocks),
            )
        else:
            tech_stocks = all_codes

        if tech_stocks:
            tags_df = fetch_concept_tags_emweb(tech_stocks, sample_size=args.concept_sample)
            if not tags_df.empty:
                tags_df.to_parquet(concept_tags_path, index=False)
                logger.info("已保存: %s (%d 行, %d 只股票, %d 个板块)",
                            concept_tags_path, len(tags_df),
                            tags_df["ts_code"].nunique(),
                            tags_df["board_name"].nunique())

                # 聚合为板块 → 成分股映射
                concept_map = build_concept_board_map(tags_df)
                concept_rows = []
                for board_name, codes in concept_map.items():
                    for c in codes:
                        concept_rows.append({"board": board_name, "ts_code": c})
                concept_df = pd.DataFrame(concept_rows)
                concept_boards_path = OUT_DIR / "concept_boards.parquet"
                concept_df.to_parquet(concept_boards_path, index=False)
                logger.info("已保存: %s (%d 行, %d 个板块)",
                            concept_boards_path, len(concept_df), len(concept_map))
            else:
                tags_df = pd.DataFrame()
        else:
            tags_df = pd.DataFrame()
    else:
        tags_df = pd.read_parquet(concept_tags_path) if concept_tags_path.exists() else pd.DataFrame()

    # --- 横向对比 ---
    if args.source in ("all",) and not sw_loaded.empty:
        stats = cross_reference(sw_loaded, csrc_df, tags_df)

        print("\n" + "=" * 60)
        print("横向对比摘要")
        print("=" * 60)

        if "semicon_ai_by_sw_industry" in stats:
            print("\n半导体/芯片/AI 概念股在申万行业的分布:")
            for ind, cnt in stats["semicon_ai_by_sw_industry"].items():
                print(f"  {ind}: {cnt} 只")

        if stats.get("semicon_ai_union", {}).get("boards_matched"):
            print(f"\n匹配到的概念板块: {stats['semicon_ai_union']['boards_matched']}")

        print(f"\n数据文件:")
        print(f"  {sw_path}                    — 申万行业分类")
        print(f"  {csrc_path}                  — 证监会行业分类")
        print(f"  {concept_tags_path}          — 概念板块标签明细")
        print(f"  {OUT_DIR / 'concept_boards.parquet'} — 概念板块 → 成分股映射")


if __name__ == "__main__":
    main()
