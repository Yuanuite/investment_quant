"""所有步骤的数据结构定义。每一步的输入/输出都是这些 dataclass 的 JSONL 序列化。"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any
import json


@dataclass
class Bar:
    symbol: str
    timestamp: str  # ISO 8601
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float = 0.0
    amount: float = 0.0
    up_limit: float = 0.0
    down_limit: float = 0.0
    is_suspended: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "Bar":
        return cls(**{k: d.get(k, 0.0 if k not in ("symbol", "timestamp", "is_suspended") else
                               "" if k in ("symbol", "timestamp") else False)
                      for k in cls.__slots__})


@dataclass
class DividendInfo:
    """分红信息。ex_date=除权除息日, register_date=股权登记日, pay_date=派息日"""
    code: str
    ex_date: str
    register_date: str
    pay_date: str
    cash_div: float = 0.0  # 每股现金分红（税前）
    stk_div: float = 0.0   # 每股送转股


@dataclass
class FactorRow:
    """单条因子记录 —— 每个 symbol/timestamp 一条。"""
    symbol: str
    timestamp: str
    close: float
    volume: float
    up_limit: float = 0.0
    down_limit: float = 0.0
    is_suspended: bool = False
    sma_20: float = 0.0
    sma_60: float = 0.0
    volatility_20: float = 0.0
    rsi_14: float = 50.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class AlphaSignal:
    symbol: str
    timestamp: str
    side: str  # "buy" | "sell" | "hold"
    expected_return: float
    confidence: float  # 0.0-1.0
    model_name: str
    reason: str = ""
    score: float = 0.0
    risk_estimate: float = 0.01


@dataclass
class PortfolioState:
    cash: float
    positions: dict[str, float]  # symbol → shares
    equity: float
    timestamp: str = ""

    @property
    def total_value(self) -> float:
        return self.equity


@dataclass
class RiskDecision:
    symbol: str
    timestamp: str
    original_signal: AlphaSignal
    approved: bool
    size: float  # 批准后的仓位大小，0 表示拒绝
    reason: str = ""


@dataclass
class Fill:
    """一笔撮合成交。"""
    symbol: str
    timestamp: str
    side: str
    size: float
    price: float
    signal_model: str = ""


@dataclass
class BacktestResult:
    total_return: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    win_rate: float
    equity_curve: list[float] = field(default_factory=list)
    information_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown_duration: int = 0
    monthly_turnover: float = 0.0
    ic_mean: float = 0.0
    icir: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    total_commission: float = 0.0
    total_slippage: float = 0.0
    # --- 基准相对指标 ---
    benchmark_return: float = 0.0
    excess_return: float = 0.0
    tracking_error: float = 0.0
    benchmark_max_drawdown: float = 0.0
    annual_win_rate_vs_benchmark: float = 0.0
    benchmark_curve: list[float] = field(default_factory=list)
    benchmark_symbol: str = ""

    def summary(self) -> str:
        base = (
            f"Return={self.total_return:.2%} Sharpe={self.sharpe:.2f} "
            f"MaxDD={self.max_drawdown:.2%} Trades={self.n_trades} WinRate={self.win_rate:.2%}"
        )
        if self.excess_return:
            base += f" Excess={self.excess_return:.2%}"
        return base


@dataclass
class FundamentalRow:
    """Fundamental/financial data per stock per report period.

    timestamp is f_ann_date (actual announcement date) for point-in-time correctness.
    report_period is the fiscal period end date (e.g. "2024-12-31").
    """
    symbol: str
    timestamp: str
    report_period: str
    roe: float = 0.0
    roa: float = 0.0
    pe_ttm: float = 0.0
    pb: float = 0.0
    debt_to_assets: float = 0.0
    gross_margin: float = 0.0
    net_margin: float = 0.0
    revenue_yoy: float = 0.0
    profit_yoy: float = 0.0
    total_mv: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class FactorMetadata:
    """Metadata per stock for filtering."""
    symbol: str
    industry: str = ""
    market_cap: float = 0.0
    is_st: bool = False
    is_suspended: bool = False


@dataclass
class TurnoverRecord:
    """Tracks position changes per rebalance period."""
    timestamp: str
    symbol: str
    old_weight: float
    new_weight: float
    turnover_contribution: float


# --- 工具函数 ---

def discover_symbols(data_dir: str) -> list[str]:
    """从数据目录自动发现标的列表（扫描 *.parquet 和 *.jsonl 文件）。"""
    from pathlib import Path
    p = Path(data_dir)
    if not p.exists():
        return []
    files = sorted(set(
        list(p.glob("*.parquet")) + list(p.glob("*.jsonl"))
    ))
    symbols = []
    seen = set()
    for f in files:
        stem = f.stem
        if "_" in stem:
            stem = stem.replace("_", ".", 1)
        if stem not in seen:
            symbols.append(stem)
            seen.add(stem)
    return symbols


# --- JSONL helpers (legacy, kept for backward compatibility) ---

def write_jsonl(path: str, items: list[Any]) -> None:
    """将 dataclass 列表写入 JSONL 文件。"""
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(asdict(item) if not isinstance(item, dict) else item, default=str) + "\n")


def read_jsonl(path: str, cls=None):
    """从 JSONL 文件读取，可选反序列化为 dataclass。"""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if cls is None:
        return rows
    return [cls(**row) for row in rows]


# --- Parquet helpers (primary format) ---

def _items_to_df(items: list[Any]) -> "pd.DataFrame":
    """将 dataclass/dict 列表转为 pandas DataFrame。"""
    import pandas as pd
    dicts = [asdict(item) if not isinstance(item, dict) else item for item in items]
    return pd.DataFrame(dicts)


def write_parquet(path: str, items: list[Any]) -> None:
    """将 dataclass 列表写入 Parquet 文件。"""
    import pandas as pd
    df = _items_to_df(items)
    df.to_parquet(path, index=False)


def read_parquet(path: str, cls=None):
    """从 Parquet 文件读取，可选反序列化为 dataclass。"""
    import pandas as pd
    df = pd.read_parquet(path)
    rows = df.to_dict("records")
    if cls is None:
        return rows
    return [cls(**{k: v for k, v in row.items() if not (isinstance(v, float) and pd.isna(v))}) for row in rows]


def read_data(path: str, cls=None):
    """自动检测格式（parquet 或 jsonl）读取数据。"""
    if path.endswith(".parquet"):
        return read_parquet(path, cls)
    return read_jsonl(path, cls)


def write_data(path: str, items: list[Any], fmt: str = "parquet") -> None:
    """写入数据，默认 Parquet 格式。"""
    if fmt == "parquet" or path.endswith(".parquet"):
        write_parquet(path, items)
    else:
        write_jsonl(path, items)
