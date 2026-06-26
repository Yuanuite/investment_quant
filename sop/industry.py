"""行业分类查询工具。提供申万行业 + 概念板块的统一加载和筛选 API。

数据文件:
    data/sw_industry.parquet    — 申万行业分类（ts_code → industry）
    data/concept_boards.parquet — 概念板块成分股（board → ts_code）
    data/concept_tags.parquet   — 概念板块标签明细（ts_code → board_name）

用法:
    from sop.industry import load_sw, load_concept_map, filter_by_industry, SectorUniverse

    sw = load_sw()                              # {ts_code: industry}
    cm = load_concept_map()                     # {board_name: [ts_code, ...]}
    codes = filter_by_industry(all_codes, ["半导体", "元器件"])

    uni = SectorUniverse.from_config(cfg)       # 从 config.yaml 构建标的池
    codes = uni.apply(all_codes)
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import logging

import pandas as pd

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data")

# 缓存：避免重复读取 parquet
_sw_cache: dict[str, str] | None = None
_concept_map_cache: dict[str, list[str]] | None = None
_concept_tags_cache: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# 数据加载（惰性 + 缓存）
# ---------------------------------------------------------------------------

def load_sw(force_reload: bool = False) -> dict[str, str]:
    """加载申万行业映射。ts_code → industry."""
    global _sw_cache
    if _sw_cache is not None and not force_reload:
        return _sw_cache

    path = _DATA_DIR / "sw_industry.parquet"
    if not path.exists():
        logger.warning("%s 不存在，返回空映射", path)
        _sw_cache = {}
        return _sw_cache

    df = pd.read_parquet(path)
    # 去重：同一 ts_code 取第一条
    _sw_cache = dict(zip(df["ts_code"], df["industry"]))
    logger.debug("申万行业: %d 只标的, %d 个行业", len(_sw_cache), df["industry"].nunique())
    return _sw_cache


def load_concept_map(force_reload: bool = False) -> dict[str, list[str]]:
    """加载概念板块 → 成分股映射。{board_name: [ts_code, ...]}."""
    global _concept_map_cache
    if _concept_map_cache is not None and not force_reload:
        return _concept_map_cache

    path = _DATA_DIR / "concept_boards.parquet"
    if not path.exists():
        logger.warning("%s 不存在，返回空映射", path)
        _concept_map_cache = {}
        return _concept_map_cache

    df = pd.read_parquet(path)
    _concept_map_cache = (
        df.groupby("board")["ts_code"]
        .apply(lambda x: sorted(x.unique().tolist()))
        .to_dict()
    )
    logger.debug("概念板块: %d 个", len(_concept_map_cache))
    return _concept_map_cache


def load_concept_tags(force_reload: bool = False) -> pd.DataFrame:
    """加载概念板块标签明细。每行 (ts_code, board_name, board_code, ...)."""
    global _concept_tags_cache
    if _concept_tags_cache is not None and not force_reload:
        return _concept_tags_cache

    path = _DATA_DIR / "concept_tags.parquet"
    if not path.exists():
        logger.warning("%s 不存在，返回空 DataFrame", path)
        _concept_tags_cache = pd.DataFrame()
        return _concept_tags_cache

    _concept_tags_cache = pd.read_parquet(path)
    logger.debug("概念标签: %d 行, %d 只股票", len(_concept_tags_cache),
                  _concept_tags_cache["ts_code"].nunique())
    return _concept_tags_cache


# ---------------------------------------------------------------------------
# 筛选 API
# ---------------------------------------------------------------------------

def filter_by_industry(codes: list[str], industries: list[str]) -> list[str]:
    """按申万行业筛选标的。

    Args:
        codes: 候选标的列表。
        industries: 申万行业名称列表（如 ["半导体", "元器件"]）。

    Returns:
        匹配的标的列表，保持输入顺序。
    """
    if not industries:
        return list(codes)
    sw = load_sw()
    return [c for c in codes if sw.get(c, "") in industries]


def filter_by_concept(codes: list[str], concepts: list[str]) -> list[str]:
    """按概念板块筛选标的。标的属于任一给定概念板块即保留。

    Args:
        codes: 候选标的列表。
        concepts: 概念板块名称列表（如 ["半导体概念", "国产芯片"]）。

    Returns:
        匹配的标的列表。
    """
    if not concepts:
        return list(codes)
    cm = load_concept_map()
    allowed: set[str] = set()
    for concept in concepts:
        allowed.update(cm.get(concept, []))
    return [c for c in codes if c in allowed]


def get_concept_stocks(concept: str) -> list[str]:
    """获取某个概念板块的全部成分股。"""
    return load_concept_map().get(concept, [])


def get_stock_concepts(ts_code: str) -> list[str]:
    """获取单只股票的全部概念板块标签。"""
    tags = load_concept_tags()
    if tags.empty:
        return []
    matched = tags[tags["ts_code"] == ts_code]
    return sorted(matched["board_name"].unique().tolist())


def get_industry_distribution(codes: list[str]) -> dict[str, int]:
    """统计标的池在申万行业的分布。"""
    sw = load_sw()
    dist: dict[str, int] = {}
    for c in codes:
        ind = sw.get(c, "未知")
        dist[ind] = dist.get(ind, 0) + 1
    return dict(sorted(dist.items(), key=lambda x: -x[1]))


# ---------------------------------------------------------------------------
# SectorUniverse: config.yaml → 标的池
# ---------------------------------------------------------------------------

class SectorUniverse:
    """从配置构建标的池。

    配置示例 (config.yaml):
        universe:
          mode: sw_industry          # all | sw_industry | concept | union | intersect
          sw_industries: ["半导体", "元器件"]
          concepts: ["半导体概念", "国产芯片"]

    支持 5 种模式:
        all          — 不做筛选，返回全部标的
        sw_industry  — 仅保留指定申万行业中的标的
        concept      — 仅保留指定概念板块中的标的
        union        — 申万行业 + 概念板块 取并集
        intersect    — 申万行业 + 概念板块 取交集（同时满足）
    """
    __slots__ = ("mode", "sw_industries", "concepts")

    def __init__(self, mode: str = "all", sw_industries: list[str] | None = None,
                 concepts: list[str] | None = None):
        self.mode = mode
        self.sw_industries = sw_industries or []
        self.concepts = concepts or []

    def apply(self, codes: list[str]) -> list[str]:
        """对候选标的列表应用筛选，返回筛选后的列表。"""
        if self.mode == "all" or not codes:
            return list(codes)

        if self.mode == "sw_industry":
            return filter_by_industry(codes, self.sw_industries)

        if self.mode == "concept":
            return filter_by_concept(codes, self.concepts)

        sw_set = set(filter_by_industry(codes, self.sw_industries))
        concept_set = set(filter_by_concept(codes, self.concepts))

        if self.mode == "union":
            return sorted(sw_set | concept_set)

        if self.mode == "intersect":
            return sorted(sw_set & concept_set)

        logger.warning("未知 universe.mode '%s'，返回全部标的", self.mode)
        return list(codes)

    def summary(self, codes: list[str]) -> str:
        """应用筛选并返回人类可读的摘要。"""
        result = self.apply(codes)
        return (
            f"标的池: {len(codes)} → {len(result)} 只 "
            f"(mode={self.mode}, sw={self.sw_industries}, concept={self.concepts})"
        )

    @classmethod
    def from_config(cls, cfg: Any) -> "SectorUniverse":
        """从 Config 对象构建。兼容 universe 段缺失的情况。"""
        try:
            u = cfg.universe
            return cls(
                mode=getattr(u, "mode", "all") if hasattr(u, "mode") else u.get("mode", "all"),
                sw_industries=getattr(u, "sw_industries", []) if hasattr(u, "sw_industries") else u.get("sw_industries", []),
                concepts=getattr(u, "concepts", []) if hasattr(u, "concepts") else u.get("concepts", []),
            )
        except (AttributeError, KeyError, TypeError):
            return cls()
