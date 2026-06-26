"""伪前瞻性实验报告生成器。

Pseudo-Forward Experiment:
  - 训练集: 2019-01-01 ~ 2022-12-31
  - 测试集: 2023-01-01 ~ 今日

输出:
  reports/pseudo_forward/
    kline_grid.png      — 2×3 K线网格（买卖点标注）
    kline_{symbol}.png  — 单股放大K线图
    dashboard.png       — 多面板指标仪表盘
"""
from __future__ import annotations

import sys, os, json, math, argparse, logging
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import read_data, discover_symbols

logger = logging.getLogger("pseudo_forward")

# —— mplfinance 可选 ——
try:
    import mplfinance as mpf
    _HAS_MPF = True
except ImportError:
    _HAS_MPF = False
    logger.warning("mplfinance 未安装，K线图将使用 matplotlib 裸绘制")

ROOT = Path(__file__).resolve().parent.parent
SIGNAL_PATH = ROOT / "data" / "signals" / "all.jsonl"
OHLCV_PATH = ROOT / "stock_daily.parquet"
RESULT_PATH = ROOT / "reports" / "result.parquet"


# ══════════════════════════════════════════════════════════════════════════════
# 中文字体
# ══════════════════════════════════════════════════════════════════════════════

def _setup_chinese_font() -> None:
    """发现并注册中文字体，确保 CJK 文字正常渲染。"""
    import matplotlib.font_manager as fm
    known_paths = [
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in known_paths:
        if Path(path).exists():
            fm.fontManager.addfont(path)
    candidates = ["Heiti TC", "STHeiti", "PingFang HK", "PingFang SC", "SimHei"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            # 同时设置 font.family 和 font.sans-serif（table 元素需要后者）
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return
    logger.info("No CJK font found, using ASCII labels")


_setup_chinese_font()


# ══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════════════════════════

def _load_ohlcv(
    ts_codes: list[str], date_start: str, date_end: str,
) -> pd.DataFrame:
    """从 stock_daily.parquet 加载指定标的和日期范围的 OHLCV 数据。"""
    date_start_str = date_start.replace("-", "")
    date_end_str = date_end.replace("-", "")
    df = pd.read_parquet(OHLCV_PATH)
    # trade_date is object (string), use string comparison
    trade_date = df["trade_date"].astype(str)
    mask = (
        df["ts_code"].isin(ts_codes) &
        (trade_date >= date_start_str) &
        (trade_date <= date_end_str)
    )
    result = df[mask].copy()
    result["trade_date_str"] = result["trade_date"].astype(str)
    result = result.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    return result


def _load_signals(date_start: str, date_end: str) -> pd.DataFrame:
    """加载 all.jsonl 信号，筛选日期范围。"""
    if not SIGNAL_PATH.exists():
        logger.warning("Signal file not found: %s", SIGNAL_PATH)
        return pd.DataFrame()
    with open(SIGNAL_PATH) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = df["timestamp"].str[:10]
    mask = (df["date"] >= date_start) & (df["date"] <= date_end)
    return df[mask].reset_index(drop=True)


def _load_backtest_result() -> dict:
    """加载回测结果。"""
    if not RESULT_PATH.exists():
      return {}
    df = pd.read_parquet(RESULT_PATH)
    if df.empty:
        return {}
    return df.iloc[0].to_dict()


def _find_top_stocks(
    signals_df: pd.DataFrame, n: int = 6,
) -> list[str]:
    """按测试期内买入信号数选出 top-N 股票。"""
    if signals_df.empty:
        return []
    buys = signals_df[signals_df["side"] == "buy"]
    if buys.empty:
        # 若没有买入信号，按总交易量选
        counts = signals_df["symbol"].value_counts()
    else:
        counts = buys["symbol"].value_counts()
    return list(counts.head(n).index)


def _build_benchmark_from_ohlcv(
    sorted_dates: list[str], initial_value: float,
) -> list[float]:
    """构建基准指数净值曲线。

    优先从 stock_daily.parquet 查找 CSI300 指数；
    回退为因子数据中全部标的的等权组合。
    """
    import pandas as pd
    # 尝试 CSI300 指数
    candidates = ["000300.SH", "sh.000300", "SH.000300", "000300"]
    for bm_code in candidates:
        df = pd.read_parquet(OHLCV_PATH)
        df = df[df["ts_code"] == bm_code]
        if len(df) < 10:
            continue
        df["date_str"] = df["trade_date"].astype(str)
        df = df.sort_values("date_str")
        price_map = dict(zip(df["date_str"], df["close"]))
        prices = []
        last_px = 0.0
        for d in sorted_dates:
            d_key = d.replace("-", "")
            px = price_map.get(d_key, 0.0)
            if px <= 0 and last_px > 0:
                px = last_px
            if px > 0:
                prices.append(px)
                last_px = px
        if len(prices) >= 2:
            norm = initial_value / prices[0]
            return [p * norm for p in prices]

    # 回退：等权组合基准（因子数据全部标的）
    logger.info("No benchmark index found, using equal-weight composite")
    return _equal_weight_benchmark(sorted_dates, initial_value)


def _equal_weight_benchmark(
    sorted_dates: list[str], initial_value: float,
) -> list[float]:
    """从因子数据构建等权组合净值作为基准。"""
    factor_dir = ROOT / "data" / "factors"
    # 收集全部标的每日收盘价
    all_prices: dict[str, dict[str, float]] = defaultdict(dict)
    symbols_set: set[str] = set()
    for fpath in sorted(factor_dir.glob("*.jsonl")):
        sym = fpath.stem.replace("_", ".")
        symbols_set.add(sym)
        rows = read_data(str(fpath))
        for r in rows:
            d = r.timestamp[:10] if hasattr(r, "timestamp") else r.get("timestamp", "")[:10]
            px = r.close if hasattr(r, "close") else r.get("close", 0)
            if d and px > 0:
                all_prices[d][sym] = px

    symbols = sorted(symbols_set)
    if len(symbols) < 2:
        return []

    # 等权组合日收益 → 净值曲线
    curve = [initial_value]
    prev_prices: dict[str, float] = {}
    for d in sorted_dates:
        prices = all_prices.get(d, {})
        if not prices:
            curve.append(curve[-1])
            continue
        daily_ret = 0.0
        count = 0
        for sym in symbols:
            cur = prices.get(sym, 0)
            prev = prev_prices.get(sym, 0)
            if cur > 0 and prev > 0:
                daily_ret += (cur - prev) / prev
                count += 1
        if count > 0:
            daily_ret /= count
        prev_prices = {**prices}
        curve.append(curve[-1] * (1 + daily_ret))

    return curve


# ══════════════════════════════════════════════════════════════════════════════
# 指标计算
# ══════════════════════════════════════════════════════════════════════════════

def _daily_returns_from_equity(equity: list[float]) -> list[float]:
    """从净值曲线推导日收益序列。"""
    if len(equity) < 2:
        return []
    return [(equity[i] - equity[i - 1]) / max(equity[i - 1], 1e-9)
            for i in range(1, len(equity))]


def _sharpe(daily_rets: list[float], periods: int = 252) -> float:
    """年化 Sharpe。"""
    if len(daily_rets) < 2:
        return 0.0
    avg = sum(daily_rets) / len(daily_rets)
    var = sum((r - avg) ** 2 for r in daily_rets) / len(daily_rets)
    std = var ** 0.5
    return (avg / std) * math.sqrt(periods) if std > 1e-12 else 0.0


def _max_drawdown(equity: list[float]) -> float:
    """最大回撤。"""
    peak = equity[0] if equity else 1.0
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
    return max_dd


def _sortino(daily_rets: list[float], periods: int = 252) -> float:
    """年化 Sortino。"""
    if len(daily_rets) < 2:
        return 0.0
    avg = sum(daily_rets) / len(daily_rets)
    downside = [r for r in daily_rets if r < 0]
    if not downside:
        return float("inf")
    dd = math.sqrt(sum(d ** 2 for d in downside) / len(daily_rets))
    return (avg / dd) * math.sqrt(periods) if dd > 1e-12 else 0.0


def _yearly_returns_from_daily(
    daily_rets: list[float], dates: list[str],
) -> dict[str, float]:
    """按日历年汇总日收益。"""
    yearly: dict[str, list[float]] = {}
    for r, d in zip(daily_rets, dates):
        y = d[:4]
        yearly.setdefault(y, []).append(r)
    return {y: sum(rets) for y, rets in yearly.items()}


def _classify_years(
    strategy_yearly: dict[str, float],
    benchmark_yearly: dict[str, float],
) -> dict[str, str]:
    """分类每个日历年：FAILURE / USEFUL / NEUTRAL。"""
    result: dict[str, str] = {}
    for y in strategy_yearly:
        sr = strategy_yearly.get(y, 0.0)
        br = benchmark_yearly.get(y, 0.0)
        excess = sr - br
        if excess < -0.05:
            result[y] = "FAILURE"
        elif excess > 0.03:
            result[y] = "USEFUL"
        else:
            result[y] = "NEUTRAL"
    return result


def _check_acceptance(metrics: dict) -> list[tuple[str, str, str]]:
    """对照接受标准逐项检查。返回 (标准, 状态, 详情)。"""
    checks = []
    # Sharpe
    s = metrics.get("sharpe", 0)
    checks.append(("Sharpe > 1.0", "PASS" if s > 1.0 else "FAIL",
                   f"Sharpe={s:.2f}"))
    # MaxDD
    dd = metrics.get("max_drawdown", 0)
    checks.append(("MaxDD < 15%", "PASS" if dd < 0.15 else "FAIL",
                   f"MaxDD={dd:.1%}"))
    # 超额收益
    excess = metrics.get("excess_return", 0)
    checks.append(("Excess > 0", "PASS" if excess > 0 else "FAIL",
                   f"Excess={excess:.2%}"))
    # 信息比率
    ir = metrics.get("information_ratio", 0)
    checks.append(("IR > 0.5", "PASS" if ir > 0.5 else "FAIL",
                   f"IR={ir:.2f}"))
    # Win rate
    wr = metrics.get("win_rate", 0)
    checks.append(("WinRate > 50%", "PASS" if wr > 0.5 else "FAIL",
                   f"WinRate={wr:.1%}"))
    # Sortino
    so = metrics.get("sortino_ratio", 0)
    checks.append(("Sortino > 0", "PASS" if so > 0 else "FAIL",
                   f"Sortino={so:.2f}"))
    # OOS 覆盖熊市
    checks.append(("Covers Bear Market", "MANUAL", "Manual review required"))
    # 参数敏感性
    checks.append(("Param Sensitivity", "MANUAL", "Needs separate analysis"))
    return checks


# ══════════════════════════════════════════════════════════════════════════════
# K线图生成
# ══════════════════════════════════════════════════════════════════════════════

def _draw_kline_matplotlib(
    ax: plt.Axes, ohlcv: pd.DataFrame, signals: pd.DataFrame,
    title: str,
) -> None:
    """用裸 matplotlib 绘制 K 线图（mplfinance 不可用时的降级方案）。"""
    data = ohlcv.reset_index(drop=True)
    width = 0.6
    for i, row in data.iterrows():
        color = "#ff3333" if row["close"] >= row["open"] else "#33aa33"
        body_low = min(row["open"], row["close"])
        body_high = max(row["open"], row["close"])
        ax.add_patch(plt.Rectangle((i - width / 2, body_low), width,
                                    body_high - body_low, color=color, zorder=3))
        ax.plot([i, i], [row["low"], body_low], color=color, linewidth=0.8, zorder=2)
        ax.plot([i, i], [body_high, row["high"]], color=color, linewidth=0.8, zorder=2)

    # 买卖标记
    for _, sig in signals.iterrows():
        idx_match = data[data["trade_date_str"] == sig["date"]]
        if idx_match.empty:
            continue
        idx = idx_match.index[0]
        px = data.loc[idx, "close"]
        if sig["side"] == "buy":
            ax.scatter(idx, data.loc[idx, "low"] * 0.98, marker="^",
                       color="limegreen", s=80, zorder=5, edgecolors="darkgreen")
        else:
            ax.scatter(idx, data.loc[idx, "high"] * 1.02, marker="v",
                       color="red", s=80, zorder=5, edgecolors="darkred")

    ax.set_title(title, fontsize=9)
    ax.set_ylabel("Price", fontsize=7)
    tick_step = max(1, len(data) // 6)
    ax.set_xticks(range(0, len(data), tick_step))
    ax.set_xticklabels(data["trade_date_str"].iloc[::tick_step], rotation=45, fontsize=6)


def _window_ohlcv_around_buys(
    data: pd.DataFrame, signals: pd.DataFrame, max_bars: int = 80,
) -> list[pd.DataFrame]:
    """将 OHLCV 按买入信号聚类切分为多个窗口（每段 ≤ max_bars 根K线）。"""
    buy_dates = sorted(set(
        pd.Timestamp(s["date"]) for _, s in signals.iterrows()
        if s["side"] == "buy" and pd.Timestamp(s["date"]) in data.index
    ))
    all_dates = data.index.tolist()
    if not buy_dates:
        return [data.iloc[-max_bars:]] if len(data) > max_bars else [data]

    idx_list = [all_dates.index(d) for d in buy_dates if d in all_dates]
    if not idx_list:
        return [data.iloc[-max_bars:] if len(data) > max_bars else data]

    # 聚类：相邻买入间距 ≤ max_bars 的归为一段
    clusters = [[idx_list[0]]]
    for idx in idx_list[1:]:
        if idx - clusters[-1][-1] <= max_bars * 1.5:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    windows = []
    for cl in clusters:
        start = max(0, cl[0] - 10)
        end = min(len(all_dates), cl[-1] + 11)
        # 硬上限
        if end - start > max_bars:
            mid = (cl[0] + cl[-1]) // 2
            start = max(0, mid - max_bars // 2)
            end = min(len(all_dates), start + max_bars)
        windows.append(data.iloc[start:end])
    return windows


def _draw_kline_mpf(
    ohlcv: pd.DataFrame, signals: pd.DataFrame,
    title: str, save_path: str | None = None,
    max_bars: int = 80,
) -> list[str]:
    """用 mplfinance 绘制 K 线图（可能多段），返回生成的文件路径列表。"""
    if ohlcv.empty:
        return []

    data = ohlcv.copy()
    data["dt"] = pd.to_datetime(data["trade_date_str"].astype(str), format="%Y%m%d")
    data = data.set_index("dt").sort_index()
    data = data.rename(columns={"vol": "volume"})
    for col in ["open", "high", "low", "close", "volume"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col])

    windows = _window_ohlcv_around_buys(data, signals, max_bars)
    paths: list[str] = []

    for wi, win_data in enumerate(windows):
        if len(win_data) < 2:
            continue
        n_bars = len(win_data)
        # 宽图日K：每根 0.38 英寸宽，最小 20 英寸
        fig_w = max(20, n_bars * 0.38)
        fig_h = max(10, fig_w * 0.5)
        seg_title = f"{title} [{wi+1}/{len(windows)}]" if len(windows) > 1 else title

        fig, axes = mpf.plot(
            win_data, type="candle", style="charles",
            title=seg_title, ylabel="",
            volume=False, figsize=(fig_w, fig_h),
            returnfig=True, warn_too_much_data=99999,
        )
        ax = axes[0]
        ax.grid(True, alpha=0.25)

        # 标注买卖点
        for side, color, marker, y_offset in [
            ("buy", "#ee0000", "^", 0.97),
            ("sell", "#00aa33", "v", 1.03),
        ]:
            sdf = signals[signals["side"] == side]
            xs, ys = [], []
            for _, sig in sdf.iterrows():
                d = pd.Timestamp(sig["date"])
                if d in win_data.index:
                    xs.append(d)
                    ys.append((win_data.loc[d, "low"] * y_offset if side == "buy"
                               else win_data.loc[d, "high"] * y_offset))
            if xs:
                ax.scatter(xs, ys, marker=marker, color=color,
                           s=160, zorder=10, edgecolors="white", linewidths=1.0)

        # 日期格式：日级别
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=15))
        plt.setp(ax.get_xticklabels(), rotation=0, ha="center", fontsize=7)
        ax.set_ylabel("Price", fontsize=8)

        if save_path:
            if len(windows) > 1:
                p = save_path.replace(".png", f"_w{wi+1}.png")
            else:
                p = save_path
            fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
            paths.append(p)
        plt.close(fig)

    return paths


def _draw_kline_on_ax(
    ax: plt.Axes, ohlcv: pd.DataFrame, signals: pd.DataFrame, sym: str,
) -> None:
    """在给定 axes 上绘制一只股票的 K 线 + 买卖标记（用于网格拼合）。"""
    if ohlcv.empty:
        return

    data = ohlcv.copy()
    data["dt"] = pd.to_datetime(data["trade_date_str"].astype(str), format="%Y%m%d")
    data = data.set_index("dt").sort_index()
    for col in ["open", "high", "low", "close"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col])

    # 窗口化：取第一段买入聚类（网格面板空间有限）
    windows = _window_ohlcv_around_buys(data, signals, max_bars=60)
    data = windows[0] if windows else data.iloc[-60:]

    if len(data) < 2:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        return

    # 用 matplotlib 画蜡烛（裸绘制，配合 mplfinance 单图保持风格一致）
    width = 0.6
    for i, (idx, row) in enumerate(data.iterrows()):
        color = "#ff3333" if row["close"] >= row["open"] else "#33aa33"
        body_l = min(row["open"], row["close"])
        body_h = max(row["open"], row["close"])
        ax.add_patch(plt.Rectangle(
            (i - width / 2, body_l), width, body_h - body_l,
            color=color, zorder=3, linewidth=0))
        ax.plot([i, i], [row["low"], body_l], color=color, linewidth=0.7, zorder=2)
        ax.plot([i, i], [body_h, row["high"]], color=color, linewidth=0.7, zorder=2)

    # 买卖标记（A股惯例：红买绿卖）
    for _, sig in signals.iterrows():
        d = pd.Timestamp(sig["date"])
        if d not in data.index:
            continue
        idx = data.index.get_loc(d)
        if isinstance(idx, slice):
            continue
        if sig["side"] == "buy":
            ax.scatter(idx, data.iloc[idx]["low"] * 0.97, marker="^",
                       color="#ee0000", s=150, zorder=10,
                       edgecolors="white", linewidths=0.8)
        else:
            ax.scatter(idx, data.iloc[idx]["high"] * 1.03, marker="v",
                       color="#00aa33", s=150, zorder=10,
                       edgecolors="white", linewidths=0.8)

    # X 轴标签
    n = len(data)
    tick_step = max(1, n // 6)
    tick_pos = list(range(0, n, tick_step))
    tick_labels = [data.index[i].strftime("%Y-%m") for i in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=7)
    ax.set_title(f"{sym}", fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))


def generate_kline_charts(
    ohlcv_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    top_stocks: list[str],
    output_dir: Path,
) -> list[str]:
    """生成 K 线网格图 + 单股放大图。返回生成的文件路径列表。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    n = len(top_stocks)
    if n == 0:
        return generated

    # 确定网格布局
    if n <= 3:
        nrows, ncols = 1, n
    elif n <= 6:
        nrows, ncols = 2, 3
    else:
        nrows, ncols = 2, 4

    if _HAS_MPF:
        # —— 先生成单股 K 线图（可能分多段） ——
        for sym in top_stocks:
            sym_ohlcv = ohlcv_df[ohlcv_df["ts_code"] == sym]
            sym_sig = signals_df[signals_df["symbol"] == sym]
            if sym_ohlcv.empty:
                continue
            n_buys = len(sym_sig[sym_sig["side"] == "buy"])
            n_sells = len(sym_sig[sym_sig["side"] == "sell"])
            base_path = str(output_dir / f"kline_{sym.replace('.', '_')}.png")
            paths = _draw_kline_mpf(
                sym_ohlcv, sym_sig,
                f"{sym}  buys={n_buys} sells={n_sells}",
                save_path=base_path, max_bars=120,
            )
            generated.extend(paths)

        # —— 用 matplotlib 子图拼合网格（高质量） ——
        grid_fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 8, nrows * 6))
        flat_axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for i, sym in enumerate(top_stocks):
            if i >= len(flat_axes):
                break
            ax = flat_axes[i]
            sym_ohlcv = ohlcv_df[ohlcv_df["ts_code"] == sym]
            sym_sig = signals_df[signals_df["symbol"] == sym]
            if sym_ohlcv.empty:
                ax.set_visible(False)
                continue
            _draw_kline_on_ax(ax, sym_ohlcv, sym_sig, sym)
        for j in range(len(top_stocks), len(flat_axes)):
            flat_axes[j].set_visible(False)
        grid_path = str(output_dir / "kline_grid.png")
        grid_fig.savefig(grid_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(grid_fig)
        generated.append(grid_path)
    else:
        # matplotlib 裸绘制模式（降级）
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 8, nrows * 6))
        flat_axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for i, sym in enumerate(top_stocks):
            if i >= len(flat_axes):
                break
            ax = flat_axes[i]
            sym_ohlcv = ohlcv_df[ohlcv_df["ts_code"] == sym]
            sym_sig = signals_df[signals_df["symbol"] == sym]
            if sym_ohlcv.empty:
                ax.set_visible(False)
                continue
            _draw_kline_on_ax(ax, sym_ohlcv, sym_sig, sym)
        for j in range(len(top_stocks), len(flat_axes)):
            flat_axes[j].set_visible(False)
        grid_path = str(output_dir / "kline_grid.png")
        fig.savefig(grid_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        generated.append(grid_path)

    return generated


def _assemble_grid(
    image_paths: list[str], rows: int, cols: int,
    figsize: tuple, output_dir: Path,
) -> str | None:
    """将单张 K 线 PNG 拼合成网格图。"""
    from PIL import Image
    if not image_paths:
        return None
    images = []
    for p in image_paths[:rows * cols]:
        try:
            images.append(Image.open(p))
        except Exception:
            continue
    if not images:
        return None

    w, h = images[0].size
    grid = Image.new("RGB", (w * min(cols, len(images)), h * ((len(images) - 1) // cols + 1)), "white")
    for i, img in enumerate(images):
        r, c = i // cols, i % cols
        # resize to uniform size
        img = img.resize((w, h))
        grid.paste(img, (c * w, r * h))

    grid_path = str(output_dir / "kline_grid.png")
    grid.save(grid_path, dpi=(150, 150))
    return grid_path


# ══════════════════════════════════════════════════════════════════════════════
# 多面板仪表盘
# ══════════════════════════════════════════════════════════════════════════════

def generate_dashboard(
    train_equity: list[float],
    test_equity: list[float],
    train_dates: list[str],
    test_dates: list[str],
    benchmark_equity: list[float],
    yearly_strat: dict[str, float],
    yearly_bench: dict[str, float],
    year_class: dict[str, str],
    acceptance: list[tuple[str, str, str]],
    train_metrics: dict,
    test_metrics: dict,
    output_path: str,
    dpi: int = 150,
) -> None:
    """生成 7 面板指标仪表盘。"""
    fig = plt.figure(figsize=(20, 26))
    gs = GridSpec(7, 2, figure=fig, hspace=0.5, wspace=0.3)

    # 合并训练和测试日期与净值
    split_idx = len(train_equity)
    all_equity = list(train_equity) + list(test_equity)
    all_dates = list(train_dates) + list(test_dates)

    # —— Row 0: 净值曲线 ——
    ax0 = fig.add_subplot(gs[0, :])
    _draw_equity_panel(ax0, all_equity, all_dates, benchmark_equity, split_idx)

    # —— Row 1: 回撤曲线 ——
    ax1 = fig.add_subplot(gs[1, :])
    _draw_drawdown_panel(ax1, all_equity, all_dates, split_idx)

    # —— Row 2 left: 年度收益对比 ——
    ax2l = fig.add_subplot(gs[2, 0])
    _draw_annual_returns(ax2l, yearly_strat, yearly_bench, year_class)

    # —— Row 2 right: 月度收益热力图 ——
    ax2r = fig.add_subplot(gs[2, 1])
    _draw_monthly_heatmap(ax2r, all_equity, all_dates)

    # —— Row 3 left: 接受标准 ——
    ax3l = fig.add_subplot(gs[3, 0])
    _draw_acceptance_table(ax3l, acceptance)

    # —— Row 3 right: 年份分类 ——
    ax3r = fig.add_subplot(gs[3, 1])
    _draw_year_classification(ax3r, year_class, yearly_strat, yearly_bench)

    # —— Row 4-6: 指标对比表 ——
    ax4 = fig.add_subplot(gs[4:, :])
    _draw_metrics_comparison(ax4, train_metrics, test_metrics)

    # 总标题
    train_ret = (all_equity[split_idx - 1] / all_equity[0] - 1) if split_idx > 0 else 0
    test_ret = (all_equity[-1] / all_equity[split_idx] - 1) if split_idx < len(all_equity) else 0
    fig.suptitle(
        f"Pseudo-Forward Experiment: Train 2019-2022 ({train_ret:.1%})  →  Test 2023+ ({test_ret:.1%})",
        fontsize=16, fontweight="bold", y=0.98,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Dashboard saved: %s", output_path)


def _draw_equity_panel(
    ax: plt.Axes, equity: list[float], dates: list[str],
    bench_equity: list[float], split_idx: int,
) -> None:
    """净值曲线面板。"""
    x = range(len(equity))
    ax.plot(x, equity, color="#2563eb", linewidth=1.5, label="Strategy", zorder=3)

    # 基准曲线对齐
    if bench_equity and len(bench_equity) <= len(equity):
        bx = range(len(bench_equity))
        ax.plot(bx, bench_equity, color="#f59e0b", linewidth=1.0,
                linestyle="--", alpha=0.8, label="Benchmark (CSI300)")

    # 训练/测试分界线
    if 0 < split_idx < len(equity):
        ax.axvline(x=split_idx, color="red", linestyle="--", linewidth=1.2, alpha=0.7)
        ax.text(split_idx - 20, ax.get_ylim()[1] * 0.95, "TRAIN",
                ha="right", fontsize=8, color="gray")
        ax.text(split_idx + 20, ax.get_ylim()[1] * 0.95, "TEST",
                ha="left", fontsize=8, color="red")

    ax.set_title("Strategy vs Benchmark Equity Curve", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.3)

    # 标注最终收益
    if len(dates) >= 2:
        total_ret = (equity[-1] - equity[0]) / equity[0] if equity[0] > 0 else 0
        ax.annotate(f"{total_ret:.1%}", xy=(len(equity) - 1, equity[-1]),
                    fontsize=8, color="#2563eb", fontweight="bold")


def _draw_drawdown_panel(
    ax: plt.Axes, equity: list[float], dates: list[str], split_idx: int,
) -> None:
    """回撤曲线面板。"""
    peak = equity[0]
    dds = []
    max_dd = 0.0
    max_dd_idx = 0
    for i, v in enumerate(equity):
        peak = max(peak, v)
        dd = (v - peak) / peak if peak > 0 else 0
        dds.append(dd)
        if dd < max_dd:
            max_dd = dd
            max_dd_idx = i

    ax.fill_between(range(len(dds)), dds, 0, color="#ef4444", alpha=0.3)
    ax.plot(dds, color="#dc2626", linewidth=1.0)
    ax.axhline(y=0, color="gray", linewidth=0.5)

    if max_dd < 0:
        ax.annotate(f"MaxDD: {max_dd:.1%}", xy=(max_dd_idx, max_dd),
                    xytext=(max_dd_idx + 30, max_dd - 0.05),
                    arrowprops=dict(arrowstyle="->", color="darkred"),
                    fontsize=9, color="darkred", fontweight="bold")

    ax.set_title("Drawdown Curve", fontsize=11, fontweight="bold")
    ax.set_ylabel("Drawdown", fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.grid(True, alpha=0.3)


def _draw_annual_returns(
    ax: plt.Axes, yearly_strat: dict[str, float], yearly_bench: dict[str, float],
    year_class: dict[str, str],
) -> None:
    """年度收益分组柱状图。"""
    years = sorted(set(list(yearly_strat.keys()) + list(yearly_bench.keys())))
    if not years:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    x = np.arange(len(years))
    width = 0.35
    s_vals = [yearly_strat.get(y, 0) for y in years]
    b_vals = [yearly_bench.get(y, 0) for y in years]
    colors = ["#22c55e" if year_class.get(y) == "USEFUL" else
              "#ef4444" if year_class.get(y) == "FAILURE" else "#9ca3af"
              for y in years]

    bars1 = ax.bar(x - width / 2, s_vals, width, label="Strategy",
                   color=colors, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, b_vals, width, label="Benchmark",
                   color="#e5e7eb", edgecolor="gray", linewidth=0.5, alpha=0.7)

    # 标注数值
    for bar, val in zip(bars1, s_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.0%}", ha="center", fontsize=6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(years, rotation=45, fontsize=7)
    ax.set_title("Annual Returns: Strategy vs Benchmark", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.grid(True, alpha=0.3, axis="y")


def _draw_monthly_heatmap(
    ax: plt.Axes, equity: list[float], dates: list[str],
) -> None:
    """月度收益热力图。"""
    monthly: dict[str, list[float]] = {}
    for eq, d in zip(equity, dates):
        if not d or len(d) < 7:
            continue
        m = d[:7]
        monthly.setdefault(m, []).append(eq)

    m_rets = {}
    for m, eqs in sorted(monthly.items()):
        if len(eqs) >= 2 and eqs[0] > 0:
            m_rets[m] = (eqs[-1] - eqs[0]) / eqs[0]

    if not m_rets:
        ax.text(0.5, 0.5, "No monthly data", ha="center", va="center",
                transform=ax.transAxes)
        return

    # 构建 year × month 矩阵
    months = sorted(m_rets.keys())
    years = sorted({m[:4] for m in months})
    matrix = np.full((len(years), 12), np.nan)
    for m, ret in m_rets.items():
        y, mo = m[:4], int(m[5:7])
        yi = years.index(y)
        matrix[yi, mo - 1] = ret

    # 裁剪全 NaN 的行和列
    valid_rows = [i for i in range(len(years)) if not np.all(np.isnan(matrix[i]))]
    if not valid_rows:
        return
    valid_cols = [j for j in range(12) if not np.all(np.isnan(matrix[:, j]))]
    matrix = matrix[np.ix_(valid_rows, valid_cols)]
    valid_years = [years[i] for i in valid_rows]
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]
    valid_months = [month_labels[j] for j in valid_cols]

    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(len(valid_months)))
    ax.set_xticklabels(valid_months, fontsize=6, rotation=45)
    ax.set_yticks(range(len(valid_years)))
    ax.set_yticklabels(valid_years, fontsize=7)
    ax.set_title("Monthly Returns Heatmap", fontsize=10, fontweight="bold")

    # 数值标注
    for i in range(len(valid_years)):
        for j in range(len(valid_months)):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1%}", ha="center", va="center",
                        fontsize=5, color="white" if abs(v) > 0.07 else "black")

    plt.colorbar(im, ax=ax, shrink=0.8, format=mticker.PercentFormatter(1.0))


def _draw_acceptance_table(
    ax: plt.Axes, acceptance: list[tuple[str, str, str]],
) -> None:
    """接受标准勾选表。"""
    ax.axis("off")
    ax.set_title("Acceptance Criteria (Test Period)", fontsize=10, fontweight="bold",
                 loc="left")

    if not acceptance:
        return

    col_labels = ["Criterion", "Status", "Detail"]
    cell_text = []
    cell_colors = []
    for criterion, status, detail in acceptance:
        cell_text.append([criterion, status, detail])
        if status == "PASS":
            cell_colors.append(["#dcfce7", "#22c55e", "#dcfce7"])
        elif status == "FAIL":
            cell_colors.append(["#fee2e2", "#ef4444", "#fee2e2"])
        else:
            cell_colors.append(["#fef9c3", "#eab308", "#fef9c3"])

    table = ax.table(
        cellText=cell_text, colLabels=col_labels,
        cellColours=cell_colors,
        colColours=["#f1f5f9"] * 3,
        loc="center", cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.5)


def _draw_year_classification(
    ax: plt.Axes, year_class: dict[str, str],
    yearly_strat: dict[str, float], yearly_bench: dict[str, float],
) -> None:
    """策略年份分类发散柱状图。"""
    years = sorted(year_class.keys())
    if not years:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    excess_vals = [yearly_strat.get(y, 0) - yearly_bench.get(y, 0) for y in years]
    colors = ["#ef4444" if year_class[y] == "FAILURE" else
              "#22c55e" if year_class[y] == "USEFUL" else "#9ca3af"
              for y in years]

    bars = ax.barh(years, excess_vals, color=colors, edgecolor="white", height=0.6)
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.axvline(x=-0.05, color="#ef4444", linestyle="--", alpha=0.5, linewidth=0.5)
    ax.axvline(x=0.03, color="#22c55e", linestyle="--", alpha=0.5, linewidth=0.5)

    for bar, val in zip(bars, excess_vals):
        ax.text(val + (0.005 if val >= 0 else -0.005), bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", ha="left" if val >= 0 else "right",
                va="center", fontsize=7, fontweight="bold")

    ax.set_title("Strategy Year Classification\n(Excess Return)", fontsize=10, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))


def _draw_metrics_comparison(
    ax: plt.Axes, train_metrics: dict, test_metrics: dict,
) -> None:
    """训练 vs 测试指标对比表。"""
    ax.axis("off")
    ax.set_title("Train (2019-2022) vs Test (2023+) Metrics Comparison",
                 fontsize=11, fontweight="bold", loc="left")

    rows = [
        ("Total Return", "total_return", "{:.1%}"),
        ("Sharpe Ratio", "sharpe", "{:.2f}"),
        ("Max Drawdown", "max_drawdown", "{:.1%}"),
        ("Sortino Ratio", "sortino_ratio", "{:.2f}"),
        ("Win Rate", "win_rate", "{:.1%}"),
        ("Excess Return", "excess_return", "{:.2%}"),
        ("Info Ratio", "information_ratio", "{:.2f}"),
        ("Tracking Error", "tracking_error", "{:.2%}"),
        ("BM Max Drawdown", "benchmark_max_drawdown", "{:.1%}"),
        ("Annual Win Rate", "annual_win_rate_vs_benchmark", "{:.0%}"),
    ]

    cell_text = []
    cell_colors = []
    for label, key, fmt in rows:
        tv = train_metrics.get(key, 0) if train_metrics else 0
        sv = test_metrics.get(key, 0) if test_metrics else 0
        delta = sv - tv
        delta_str = f"{delta:+.2f}" if isinstance(delta, float) else "-"
        cell_text.append([label, fmt.format(tv), fmt.format(sv), delta_str])
        # color delta
        if abs(delta) < 1e-9:
            cell_colors.append(["#f1f5f9"] * 4)
        elif delta > 0:
            cell_colors.append(["#f1f5f9", "#f1f5f9", "#f1f5f9", "#dcfce7"])
        else:
            cell_colors.append(["#f1f5f9", "#f1f5f9", "#f1f5f9", "#fee2e2"])

    col_labels = ["Metric", "Train", "Test", "Δ"]
    table = ax.table(
        cellText=cell_text, colLabels=col_labels,
        cellColours=cell_colors,
        colColours=["#e2e8f0"] * 4,
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 2.0)


# ══════════════════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════════════════

def generate_pseudo_forward_report(
    train_start: str = "2019-01-01",
    train_end: str = "2022-12-31",
    test_start: str = "2023-01-01",
    test_end: str = "",
    top_n: int = 6,
    output_dir: str = "",
    dpi: int = 150,
    dry_run: bool = True,
) -> None:
    """主函数：加载数据 + 计算指标 + 生成图表。"""
    if not test_end:
        from datetime import date
        test_end = date.today().strftime("%Y-%m-%d")

    out_dir = Path(output_dir) if output_dir else ROOT / "reports" / "pseudo_forward"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data: train=%s~%s  test=%s~%s",
                train_start, train_end, test_start, test_end)

    # —— 加载信号 ——
    train_signals = _load_signals(train_start, train_end)
    test_signals = _load_signals(test_start, test_end)
    all_signals = _load_signals(train_start, test_end)

    # —— 加载 OHLCV（仅 top 股票 + 基准） ——
    top_stocks = _find_top_stocks(test_signals, n=top_n)
    factor_symbols = discover_symbols(str(ROOT / "data" / "factors"))
    benchmark_sym = cfg.benchmark_symbol.replace(".", "").upper()
    if benchmark_sym:
        factor_symbols.append(benchmark_sym)

    print(f"\n{'='*60}")
    print(f"Pseudo-Forward Experiment Report")
    print(f"{'='*60}")
    print(f"Train: {train_start} ~ {train_end}")
    print(f"Test:  {test_start} ~ {test_end}")
    print(f"Signals - Train: {len(train_signals)}, Test: {len(test_signals)}")
    print(f"Top {top_n} stocks (by buy signals):")
    for s in top_stocks:
        b = len(test_signals[(test_signals["symbol"] == s) & (test_signals["side"] == "buy")])
        s_ = len(test_signals[(test_signals["symbol"] == s) & (test_signals["side"] == "sell")])
        print(f"  {s}: {b} buys, {s_} sells")

    if dry_run:
        print(f"\n[Dry-run] 数据就绪，{len(top_stocks)} 只 top 股票待可视化。")
        print(f"使用 --execute 生成 PNG 图表。")
        return

    # —— 完整数据加载（execute 模式） ——
    ohlcv_df = _load_ohlcv(
        list(set(top_stocks + factor_symbols)),
        train_start, test_end,
    )

    # —— 构建策略净值曲线（从信号 + 收盘价近似） ——
    # 简化：用因子数据中的收盘价构建等权组合净值
    factor_dir = ROOT / "data" / "factors"
    all_dates_set: set[str] = set()
    price_data: dict[str, dict[str, float]] = defaultdict(dict)
    for sym in factor_symbols:
        path = factor_dir / f"{sym.replace('.', '_')}.jsonl"
        if not path.exists():
            continue
        rows = read_data(str(path))
        for r in rows:
            d = r.timestamp[:10] if hasattr(r, "timestamp") else r.get("timestamp", "")[:10]
            if d and train_start <= d <= test_end:
                px = r.close if hasattr(r, "close") else r.get("close", 0)
                if px > 0:
                    price_data[d][sym] = px
                    all_dates_set.add(d)

    sorted_dates = sorted(all_dates_set)
    if not sorted_dates:
        logger.error("No price data found in factor files!")
        return

    # 等权组合净值
    initial = 1_000_000.0
    equity = [initial]
    n_symbols = len(factor_symbols)
    for d in sorted_dates:
        prices = price_data.get(d, {})
        if not prices:
            equity.append(equity[-1])
            continue
        daily_ret = sum(
            (prices.get(s, 0) / price_data.get(sorted_dates[max(0, sorted_dates.index(d) - 1)], {}).get(s, prices.get(s, 1)))
            - 1 if price_data.get(sorted_dates[max(0, sorted_dates.index(d) - 1)], {}).get(s, 0) > 0 else 0
            for s in factor_symbols
        ) / n_symbols if n_symbols > 0 else 0
        equity.append(equity[-1] * (1 + daily_ret))

    # 简化：直接用 result.parquet 的 equity_curve
    bt_result = _load_backtest_result()
    equity_curve = bt_result.get("equity_curve", equity)
    benchmark_curve = bt_result.get("benchmark_curve", [])

    # 如果 result.parquet 无基准曲线，从 stock_daily.parquet 构建 CSI300 基准
    if not benchmark_curve or len(benchmark_curve) < 2:
        benchmark_curve = _build_benchmark_from_ohlcv(sorted_dates, initial)
        logger.info("Built benchmark curve from stock_daily.parquet (%d points)",
                    len(benchmark_curve))

    # 分割训练/测试
    split_date = test_start
    train_dates = [d for d in sorted_dates if d < split_date]
    test_dates = [d for d in sorted_dates if d >= split_date]
    split_idx = len(train_dates)

    # —— 计算指标 ——
    daily_rets = _daily_returns_from_equity(equity_curve)
    train_rets = daily_rets[:max(0, split_idx - 1)] if split_idx > 0 else []
    test_rets = daily_rets[max(0, split_idx - 1):] if split_idx < len(daily_rets) else []

    train_metrics = {
        "total_return": (equity_curve[split_idx - 1] / equity_curve[0] - 1) if split_idx > 1 else 0,
        "sharpe": _sharpe(train_rets),
        "max_drawdown": _max_drawdown(equity_curve[:split_idx]) if split_idx > 0 else 0,
        "sortino_ratio": _sortino(train_rets),
        "win_rate": bt_result.get("win_rate", 0),
        "excess_return": ((equity_curve[split_idx-1]/equity_curve[0]) -
                          (benchmark_curve[split_idx-1]/benchmark_curve[0])
                          if split_idx > 1 and len(benchmark_curve) > split_idx else 0),
        "information_ratio": 0.0,
        "tracking_error": 0.0,
        "benchmark_max_drawdown": _max_drawdown(benchmark_curve[:split_idx]) if len(benchmark_curve) > split_idx else 0,
        "annual_win_rate_vs_benchmark": bt_result.get("annual_win_rate_vs_benchmark", 0),
    }

    test_eq = equity_curve[split_idx:] if split_idx < len(equity_curve) else []
    # 从实际数据计算测试期指标（不依赖旧的 result.parquet）
    test_total_ret = (test_eq[-1] / test_eq[0] - 1) if len(test_eq) > 1 else 0
    # 基准测试期收益
    bench_test_eq = benchmark_curve[split_idx:] if split_idx < len(benchmark_curve) else []
    bench_test_ret = (bench_test_eq[-1] / bench_test_eq[0] - 1) if len(bench_test_eq) > 1 else 0
    test_excess = test_total_ret - bench_test_ret

    # 计算测试期 IR: mean(test_active) / std(test_active) * sqrt(252)
    test_active = []
    if len(test_rets) == len(bench_test_eq) - 1:
        bench_test_rets = _daily_returns_from_equity(bench_test_eq)
        test_active = [test_rets[i] - bench_test_rets[i] for i in range(min(len(test_rets), len(bench_test_rets)))]
    test_ir = 0.0
    if len(test_active) >= 2:
        avg_active = sum(test_active) / len(test_active)
        var_active = sum((r - avg_active)**2 for r in test_active) / len(test_active)
        std_active = var_active ** 0.5
        test_ir = (avg_active / std_active) * math.sqrt(252) if std_active > 1e-12 else 0.0

    test_metrics = {
        "total_return": test_total_ret,
        "sharpe": _sharpe(test_rets),
        "max_drawdown": _max_drawdown(test_eq),
        "sortino_ratio": _sortino(test_rets),
        "win_rate": bt_result.get("win_rate", 0),
        "excess_return": test_excess,
        "information_ratio": test_ir,
        "tracking_error": 0.0,
        "benchmark_max_drawdown": _max_drawdown(bench_test_eq) if bench_test_eq else 0,
        "annual_win_rate_vs_benchmark": bt_result.get("annual_win_rate_vs_benchmark", 0),
    }

    # 年度分类
    full_daily_rets = train_rets + test_rets
    all_dates_list = sorted_dates if sorted_dates else train_dates + test_dates
    yearly_strat = _yearly_returns_from_daily(full_daily_rets, all_dates_list)
    # 基准收益：用 benchmark_curve 推导
    bench_daily = _daily_returns_from_equity(benchmark_curve) if benchmark_curve else full_daily_rets
    bench_dates = all_dates_list[:len(bench_daily)] if len(bench_daily) <= len(all_dates_list) else all_dates_list
    yearly_bench = _yearly_returns_from_daily(bench_daily, bench_dates)
    year_class = _classify_years(yearly_strat, yearly_bench)

    # 接受标准
    acceptance = _check_acceptance(test_metrics)

    print(f"\nMetrics Summary:")
    print(f"  Train: ret={train_metrics['total_return']:.1%}  sharpe={train_metrics['sharpe']:.2f}  maxDD={train_metrics['max_drawdown']:.1%}")
    print(f"  Test:  ret={test_metrics['total_return']:.1%}  sharpe={test_metrics['sharpe']:.2f}  maxDD={test_metrics['max_drawdown']:.1%}")
    print(f"\nYear Classification:")
    for y in sorted(year_class.keys()):
        print(f"  {y}: {year_class[y]:10s}  strat={yearly_strat.get(y,0):.1%}  bench={yearly_bench.get(y,0):.1%}  excess={yearly_strat.get(y,0)-yearly_bench.get(y,0):.1%}")
    print(f"\nAcceptance Criteria:")
    for criterion, status, detail in acceptance:
        icon = "✅" if status == "PASS" else ("❌" if status == "FAIL" else "⚠️")
        print(f"  {icon} {criterion}: {detail}")

    # —— 生成 K 线图 ——
    print(f"\nGenerating K-line charts for top {len(top_stocks)} stocks...")
    kline_files = generate_kline_charts(ohlcv_df, test_signals, top_stocks, out_dir)
    for f in kline_files:
        print(f"  -> {f}")

    # —— 生成仪表盘 ——
    print(f"\nGenerating dashboard...")
    train_eq = equity_curve[:split_idx + 1] if split_idx < len(equity_curve) else equity_curve
    test_eq = equity_curve[split_idx:] if split_idx < len(equity_curve) else [equity_curve[-1]]

    generate_dashboard(
        train_equity=train_eq,
        test_equity=test_eq,
        train_dates=train_dates,
        test_dates=test_dates,
        benchmark_equity=benchmark_curve,
        yearly_strat=yearly_strat,
        yearly_bench=yearly_bench,
        year_class=year_class,
        acceptance=acceptance,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        output_path=str(out_dir / "dashboard.png"),
        dpi=dpi,
    )
    print(f"  -> {out_dir / 'dashboard.png'}")

    print(f"\n{'='*60}")
    print(f"Report complete: {out_dir}")
    print(f"{'='*60}")


def main():
    ap = argparse.ArgumentParser(description="Pseudo-Forward Experiment Report")
    ap.add_argument("--train-start", default="2019-01-01")
    ap.add_argument("--train-end", default="2022-12-31")
    ap.add_argument("--test-start", default="2023-01-01")
    ap.add_argument("--test-end", default="")
    ap.add_argument("--top-n", type=int, default=6)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--execute", action="store_true",
                    help="生成 PNG 文件（默认 dry-run 仅预览）")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    generate_pseudo_forward_report(
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        top_n=args.top_n,
        output_dir=args.output_dir,
        dpi=args.dpi,
        dry_run=not args.execute,
    )


if __name__ == "__main__":
    main()
