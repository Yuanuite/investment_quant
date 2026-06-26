"""Step 1: 数据获取。支持模拟数据 / BaoStock / Tushare 三种数据源。

用法:
    python scripts/01_fetch.py                          # 默认模拟数据
    python scripts/01_fetch.py --source baostock        # BaoStock K线（主力）
    python scripts/01_fetch.py --source baostock --adjustment backward  # 后复权
    python scripts/01_fetch.py --source synthetic --symbols sh.600000,sz.000001  # 自定义标的
"""
from __future__ import annotations
import sys, random, argparse, logging
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg, Config
from sop.schemas import Bar, write_parquet

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("01_fetch")

# A 股测试标的（BaoStock 格式）—— 覆盖沪深两市、不同市值规模的蓝筹 + 中盘
A_SHARE_DEFAULTS = [
    "sh.600000",  # 浦发银行
    "sh.600036",  # 招商银行
    "sh.600519",  # 贵州茅台
    "sh.600887",  # 伊利股份
    "sz.000001",  # 平安银行
    "sz.000333",  # 美的集团
    "sz.000858",  # 五粮液
    "sz.002415",  # 海康威视
]


def generate_synthetic(symbol: str, start: str, end: str, seed: int = 42) -> list[Bar]:
    """生成模拟 OHLCV 数据 —— 方便立刻跑通全流程。"""
    rng = random.Random(f"{symbol}{seed}")
    t0 = datetime.fromisoformat(start)
    t1 = datetime.fromisoformat(end)
    days = (t1 - t0).days
    bars = []
    price = rng.uniform(50, 500)
    for i in range(days):
        ts = (t0 + timedelta(days=i)).isoformat()
        ret = rng.gauss(0.0003, 0.015)
        close = price * (1 + ret)
        high = close * (1 + abs(rng.gauss(0, 0.008)))
        low = close * (1 - abs(rng.gauss(0, 0.008)))
        open_ = low + rng.random() * (high - low)
        vol = rng.uniform(100_000, 10_000_000)
        bars.append(Bar(symbol, ts, round(open_, 4), round(high, 4),
                        round(low, 4), round(close, 4), round(vol, 2)))
        price = close
    return bars


def fetch_real(symbols: list[str], source: str, cfg: Config) -> dict[str, list[Bar]]:
    """从真实数据源获取 K 线数据。"""
    from src.data_fetcher import AShareFetcher

    fetcher = AShareFetcher(
        tushare_token=cfg.tushare_token,
        kline_source=source,
    )
    return fetcher.fetch_kline(
        symbols, cfg.start_date, cfg.end_date,
        adjustment=cfg.adjustment_mode,
    )


def main():
    parser = argparse.ArgumentParser(description="Step 1: 数据获取")
    parser.add_argument("--source", default="synthetic",
                        choices=["synthetic", "baostock", "tushare"],
                        help="数据源 (default: synthetic)")
    parser.add_argument("--symbols", default="",
                        help="逗号分隔的标的代码，空则使用 config 中的默认值")
    parser.add_argument("--adjustment", default="",
                        choices=["forward", "backward", "none"],
                        help="复权方式 (default: config 中的设置)")
    args = parser.parse_args()

    # 确定标的列表
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    elif args.source != "synthetic" and cfg.symbols == ["SPY", "QQQ", "AAPL"]:
        symbols = A_SHARE_DEFAULTS
    else:
        symbols = cfg.symbols

    if args.adjustment:
        cfg.adjustment_mode = args.adjustment

    out_dir = Path(cfg.data_dir) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 获取数据
    if args.source == "synthetic":
        all_bars: dict[str, list[Bar]] = {
            sym: generate_synthetic(sym, cfg.start_date, cfg.end_date)
            for sym in symbols
        }
    else:
        all_bars = fetch_real(symbols, args.source, cfg)

    # 写入 Parquet
    for sym, bars in all_bars.items():
        if not bars:
            logger.warning("无数据: %s，跳过", sym)
            continue
        # 文件名兼容：将 '.' 替换为 '_'（如 sh.600000 → sh_600000）
        fname = sym.replace(".", "_")
        path = out_dir / f"{fname}.parquet"
        write_parquet(str(path), bars)
        logger.info("[01_fetch] %s: %d bars → %s", sym, len(bars), path)

    if not all_bars:
        logger.warning("未获取到任何数据！请检查数据源是否可用。")
        return
    logger.info("完成: %d 个标的", len(all_bars))


if __name__ == "__main__":
    main()
