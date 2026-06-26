"""全局配置。改参数不改代码。支持 YAML 文件 + dataclass 双模式。"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ValueConfig:
    """价值因子参数 —— 分层决策 Layer 1 门控。"""
    pe_percentile_low: float = 0.30
    pe_percentile_high: float = 0.70
    roe_min_5y: float = 0.15
    roe_std_max_5y: float = 0.05
    fcf_positive_years: int = 5
    dividend_years: int = 3
    bond_yield_10y: float = 0.028
    tier_gold_max_pct: float = 0.15
    tier_silver_max_pct: float = 0.10
    tier_none_max_pct: float = 0.05


@dataclass
class UniverseConfig:
    """标的池筛选配置。"""
    mode: str = "all"                # all | sw_industry | concept | union | intersect
    sw_industries: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)


@dataclass
class Config:
    # —— 数据源 ——
    data_dir: str = str(ROOT / "data")
    symbols: list[str] = field(default_factory=lambda: ["SPY", "QQQ", "AAPL"])
    data_source_kline: str = "synthetic"     # "baostock" | "tushare" | "synthetic"
    data_source_fundamental: str = "synthetic"  # "tushare" | "baostock" | "synthetic"
    tushare_token: str = ""
    adjustment_mode: str = "forward"          # "forward" | "backward" | "none"
    benchmark_symbol: str = "sh.000300"       # CSI 300 作为默认基准

    # —— 回测 ——
    start_date: str = "2024-01-01"
    end_date: str = "2025-01-01"
    initial_cash: float = 100_000.0
    rebalance_frequency: str = "daily"        # "daily" | "monthly" | "quarterly"

    # —— 组合 ——
    portfolio_mode: str = "single"            # "single" | "core_satellite"
    core_pct: float = 0.70
    satellite_pct: float = 0.30
    core_symbol: str = "sh.510300"            # CSI 300 ETF (BaoStock 格式)

    # —— 交易费用 ——
    open_commission: float = 0.0003
    close_commission: float = 0.0003
    open_tax: float = 0.0
    close_tax: float = 0.001
    min_commission: float = 5.0

    # —— 滑点 ——
    slippage_type: str = "pricerelated"       # "fixed" | "pricerelated"
    slippage_value: float = 0.001             # 0.1% for pricerelated, e.g. 0.01 for fixed

    # —— 风控 ——
    max_position_pct: float = 0.10
    max_drawdown_pct: float = 0.20
    max_positions: int = 5
    max_monthly_turnover: float = 0.40

    # —— 因子 ——
    sma_periods: tuple[int, int] = (20, 60)
    volatility_period: int = 20
    rsi_period: int = 14
    bb_period: int = 20

    # —— Alpha 模型权重 ——
    alpha_weights: dict[str, float] = field(default_factory=lambda: {
        "momentum": 1.0,
        "mean_reversion": 1.0,
        "value_gate": 1.5,
        "valuation_quantile": 1.0,
        "quality_composite": 1.0,
    })

    # —— 标的池 ——
    universe: UniverseConfig = field(default_factory=UniverseConfig)

    # —— 价值因子（分层决策 Layer 1）——
    value: ValueConfig = field(default_factory=ValueConfig)

    # —— 输出 ——
    output_dir: str = str(ROOT / "reports")

    # —— 仿真 ——
    sim_data_path: str = str(ROOT / "data" / "simulation_results")

    @classmethod
    def from_yaml(cls, path: str | None = None) -> "Config":
        """从 YAML 文件加载配置，覆盖 dataclass 默认值。

        YAML 文件不存在或某字段未设置时，保留 dataclass 默认值。
        """
        import sys
        cfg = cls()

        yaml_path = Path(path) if path else ROOT / "config.yaml"
        if not yaml_path.exists():
            return cfg

        try:
            yaml = sys.modules.get("yaml")
            if yaml is None:
                import yaml as _yaml
                yaml = _yaml
        except ImportError:
            # 无 PyYAML：手动解析简单 YAML（仅支持我们需要的层级结构）
            raw = _parse_simple_yaml(yaml_path.read_text())
            _apply_yaml_dict(cfg, raw)
            return cfg

        with open(yaml_path) as f:
            raw = yaml.safe_load(f)
        if raw is None:
            return cfg
        _apply_yaml_dict(cfg, raw)
        return cfg


# YAML key → dataclass field 映射（YAML 用更友好的短键名）
_YAML_FIELD_MAP: dict[str, dict[str, str]] = {
    "data": {
        "source_kline": "data_source_kline",
        "source_fundamental": "data_source_fundamental",
        "tushare_token": "tushare_token",
        "adjustment": "adjustment_mode",
        "symbols": "symbols",
    },
    "backtest": {
        "start_date": "start_date",
        "end_date": "end_date",
        "initial_cash": "initial_cash",
        "rebalance_frequency": "rebalance_frequency",
        "benchmark": "benchmark_symbol",
    },
    "portfolio": {
        "mode": "portfolio_mode",
        "core_pct": "core_pct",
        "satellite_pct": "satellite_pct",
        "core_symbol": "core_symbol",
    },
    "commission": {
        "open_commission": "open_commission",
        "close_commission": "close_commission",
        "open_tax": "open_tax",
        "close_tax": "close_tax",
        "min_commission": "min_commission",
    },
    "slippage": {
        "type": "slippage_type",
        "value": "slippage_value",
    },
    "risk": {
        "max_position_pct": "max_position_pct",
        "max_drawdown_pct": "max_drawdown_pct",
        "max_positions": "max_positions",
        "max_monthly_turnover": "max_monthly_turnover",
    },
    "simulation": {
        "data_path": "sim_data_path",
    },
    "universe": {
        "mode": "mode",
        "sw_industries": "sw_industries",
        "concepts": "concepts",
    },
    "value": {
        "pe_percentile_low": "pe_percentile_low",
        "pe_percentile_high": "pe_percentile_high",
        "roe_min_5y": "roe_min_5y",
        "roe_std_max_5y": "roe_std_max_5y",
        "fcf_positive_years": "fcf_positive_years",
        "dividend_years": "dividend_years",
        "bond_yield_10y": "bond_yield_10y",
        "tier_gold_max_pct": "tier_gold_max_pct",
        "tier_silver_max_pct": "tier_silver_max_pct",
        "tier_none_max_pct": "tier_none_max_pct",
    },
}


def _apply_yaml_dict(cfg: Config, raw: dict) -> None:
    """将 YAML 字典映射到 Config 字段。"""
    for section, field_map in _YAML_FIELD_MAP.items():
        section_data = raw.get(section, {})
        if not isinstance(section_data, dict):
            continue
        # 嵌套 dataclass 节（universe, value）
        if section in ("universe", "value") and hasattr(cfg, section):
            for yaml_key, field_name in field_map.items():
                if yaml_key in section_data and hasattr(getattr(cfg, section), field_name):
                    setattr(getattr(cfg, section), field_name, section_data[yaml_key])
            continue
        for yaml_key, field_name in field_map.items():
            if yaml_key in section_data and hasattr(cfg, field_name):
                setattr(cfg, field_name, section_data[yaml_key])

    # alpha_weights
    aw = raw.get("alpha_weights")
    if isinstance(aw, dict):
        cfg.alpha_weights = aw


def _parse_simple_yaml(content: str) -> dict:
    """极简 YAML 解析器 —— 仅支持我们 config.yaml 中使用的层级结构。

    避免引入 PyYAML 依赖，保持零外部依赖原则。
    """
    result: dict = {}
    stack: list[tuple[int, dict]] = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        # 去除行内注释
        if " #" in stripped:
            stripped = stripped[:stripped.index(" #")]

        if ":" in stripped and not stripped.startswith("-"):
            key, _, val = stripped.partition(":")
            key = key.strip().strip('"')
            val = val.strip()

            if val == "":
                # 嵌套节点
                new_dict: dict = {}
                while stack and stack[-1][0] >= indent:
                    stack.pop()
                if stack:
                    stack[-1][1][key] = new_dict
                else:
                    result[key] = new_dict
                stack.append((indent, new_dict))
            else:
                # 标量值
                val = val.strip('"').strip("'")
                parsed = _parse_yaml_value(val)
                while stack and stack[-1][0] >= indent:
                    stack.pop()
                if stack:
                    stack[-1][1][key] = parsed
                else:
                    result[key] = parsed
        elif stripped.startswith("- "):
            # 列表项
            item = stripped[2:].strip().strip('"').strip("'")
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if stack:
                parent = stack[-1][1]
                # 找到当前键
                pass  # 简单列表处理：存为 list
    return result


def _parse_yaml_value(val: str):
    """解析 YAML 标量值。"""
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() in ("null", "~", ""):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


# 全局配置实例：优先从 config.yaml 加载，不存在则用默认值
cfg = Config.from_yaml()
