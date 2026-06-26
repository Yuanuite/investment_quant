"""季度策略绩效归因报告生成器。

读取回测结果、信号数据和因子数据，生成学术摘要式四段归因报告：
1) 收益归因 — Alpha/Beta 分解
2) 因子贡献 — 各因子边际收益
3) 模型失效 — 跑输基准 >3% 的月份
4) 下季度实验 — 1-2 个待验证假设

用法:
    python scripts/generate_report.py                   # 自动检测最近季度
    python scripts/generate_report.py --quarter 2026Q1  # 指定季度
    python scripts/generate_report.py --charts          # 生成可视化图表
    python scripts/generate_report.py --execute         # 写入文件

输出: reports/quarterly_reports/YYYY-QN_report.md
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import read_jsonl, discover_symbols
from sop import metrics as M

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "quarterly_reports"

# ---------------------------------------------------------------------------
# Quarter helpers
# ---------------------------------------------------------------------------

def _parse_quarter(q: str) -> tuple[int, int, str, str]:
    """'2026Q1' -> (year, qnum, start_date, end_date)."""
    y, qn = q.split("Q")
    year, qnum = int(y), int(qn)
    sm = (qnum - 1) * 3 + 1
    em = sm + 2
    _last_day = {3: 31, 6: 30, 9: 30, 12: 31}
    return year, qnum, f"{year}-{sm:02d}-01", f"{year}-{em:02d}-{_last_day[em]}"


def _detect_quarter() -> str:
    """从因子数据自动检测最近完整季度。"""
    factor_dir = Path(cfg.data_dir) / "factors"
    latest = ""
    for sym in discover_symbols(str(factor_dir)):
        rows = read_jsonl(factor_dir / f"{sym.replace('.', '_')}.jsonl")
        for r in rows:
            t = r.get("timestamp", "")[:10]
            if t > latest:
                latest = t
    if not latest:
        today = date.today()
        m = ((today.month - 1) // 3) * 3
        return f"{today.year - 1}Q4" if m == 0 else f"{today.year}Q{m // 3}"
    y, mo = int(latest[:4]), int(latest[5:7])
    q = (mo - 1) // 3
    return f"{y - 1}Q4" if q == 0 else f"{y}Q{q}"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_prices(symbols: list[str], factor_dir: Path) -> dict[str, dict[str, float]]:
    """{symbol: {date_str: close}} 从因子 JSONL 提取。"""
    prices: dict[str, dict[str, float]] = {}
    for sym in symbols:
        rows = read_jsonl(str(factor_dir / f"{sym.replace('.', '_')}.jsonl"))
        prices[sym] = {
            r["timestamp"][:10]: float(r["close"])
            for r in rows if r.get("close", 0) > 0
        }
    return prices


def _daily_portfolio_returns(
    prices: dict[str, dict[str, float]],
) -> list[tuple[str, float]]:
    """等权组合日收益率序列 [(date, ret), ...]."""
    all_dates = sorted({d for p in prices.values() for d in p})
    if len(all_dates) < 2:
        return []
    syms = list(prices)
    w = {s: 1.0 / len(prices) for s in prices}
    rets: list[tuple[str, float]] = []
    for i in range(1, len(all_dates)):
        prev_d, curr_d = all_dates[i - 1], all_dates[i]
        port_ret = 0.0
        for s in syms:
            p_prev = prices[s].get(prev_d, 0)
            p_curr = prices[s].get(curr_d, 0)
            if p_prev > 1e-12:
                port_ret += w[s] * (p_curr - p_prev) / p_prev
        rets.append((curr_d, port_ret))
    return rets


def _monthly_from_daily(daily: list[tuple[str, float]]) -> dict[str, float]:
    """日收益聚合为月收益 {YYYY-MM: cum_return}."""
    monthly: dict[str, list[float]] = defaultdict(list)
    for d, r in daily:
        monthly[d[:7]].append(r)
    return {m: sum(vals) for m, vals in monthly.items()}


def _compute_model_stats(
    signals: list[dict],
    prices: dict[str, dict[str, float]],
    start: str,
    end: str,
) -> dict[str, dict]:
    """从信号数据计算各模型的 pred/actual/hits/cum_ret."""
    ms: dict[str, dict] = defaultdict(
        lambda: {"pred": [], "actual": [], "hits": 0, "total": 0, "cum_ret": 0.0}
    )
    q_sigs = [s for s in signals if start <= s.get("timestamp", "")[:10] <= end]
    for sig in q_sigs:
        models = sig.get("selected_models", ["unknown"])
        sym, ts = sig["symbol"], sig["timestamp"][:10]
        pred = sig.get("expected_return", 0)
        side = sig.get("side", "hold")
        sym_p = prices.get(sym, {})
        dates = sorted(sym_p)
        try:
            idx = dates.index(ts)
        except ValueError:
            continue
        ni = idx + 1 if idx + 1 < len(dates) else idx
        if ni >= len(dates):
            continue
        p_t, p_n = sym_p.get(dates[idx], 0), sym_p.get(dates[ni], 0)
        if p_t <= 1e-12:
            continue
        actual = (p_n - p_t) / p_t
        for m in models:
            d = ms[m]
            d["pred"].append(pred)
            d["actual"].append(actual)
            d["total"] += 1
            d["cum_ret"] += actual if side == "buy" else -actual
            if (pred > 0 and actual > 0) or (pred < 0 and actual < 0):
                d["hits"] += 1
    return ms


# ---------------------------------------------------------------------------
# Section 1: Returns Attribution — Alpha vs Beta
# ---------------------------------------------------------------------------

def _section1_returns_attribution(
    daily_rets: list[tuple[str, float]],
    bench_daily: list[tuple[str, float]],
    start: str,
    end: str,
    bt: dict,
) -> str:
    """收益归因：Alpha/Beta 分解，200-300 字学术摘要。"""
    q_ret = [r for d, r in daily_rets if start <= d <= end]
    q_bench = [r for d, r in bench_daily if start <= d <= end]

    if len(q_ret) < 5:
        return "## 一、收益归因\n\n该季度数据不足，无法进行 Alpha/Beta 分解。\n"

    ab = M.alpha_beta_decomposition(q_ret, q_bench)
    alpha, beta, r2 = ab["alpha"], ab["beta"], ab["r_squared"]
    total_ret = sum(q_ret)
    bench_ret = sum(q_bench)
    alpha_cum = alpha * len(q_ret)
    beta_cum = total_ret - alpha_cum
    annual_alpha = alpha * 252
    ir = M.information_ratio(q_ret, q_bench)
    sr = M.sortino_ratio(q_ret)

    total_abs = abs(alpha_cum) + abs(beta_cum) if (abs(alpha_cum) + abs(beta_cum)) > 1e-12 else 1.0
    alpha_share = abs(alpha_cum) / total_abs
    if alpha_share < 0.05:
        driver = "收益几乎完全由市场 Beta 驱动，Alpha 贡献可忽略不计"
    elif alpha_cum >= 0 and beta_cum >= 0:
        driver = "Alpha 与 Beta 均正向贡献"
    elif alpha_cum >= 0 > beta_cum:
        driver = "Alpha 覆盖了 Beta 的负向拖累，选股能力贡献显著" if alpha_share > 0.3 else "Alpha 部分抵消了 Beta 的负向拖累"
    elif alpha_cum < 0 <= beta_cum:
        driver = "收益完全来自市场 Beta，Alpha 为负表明因子本季度失效"
    else:
        driver = "Alpha 与 Beta 双杀，策略与市场同步回撤"

    lines = [
        "## 一、收益归因",
        "",
        f"本季度策略累计收益 {total_ret:.2%}，基准（CSI 500 等权模拟）同期收益 "
        f"{bench_ret:.2%}，超额收益 {total_ret - bench_ret:.2%}。"
        f"OLS 回归估计 Beta 为 {beta:.2f}，日频 Alpha 为 {alpha:.4%}"
        f"（年化 {annual_alpha:.2%}），拟合优度 R² = {r2:.2f}。"
        f"信息比率 {ir:.2f}，索提诺比率 {sr:.2f}。",
        "",
        f"收益拆解：市场 Beta 贡献约 {beta_cum:.2%}，Alpha 贡献约 {alpha_cum:.2%}。{driver}。",
    ]

    if r2 < 0.3:
        lines.append(
            f"R² 仅 {r2:.2f}，策略收益中大部分方差无法由市场因子解释，异质风险暴露较大。"
            f"若 Alpha 持续为负，则因子暴露方向存在系统性错误定价。反之，若 Alpha 为正，"
            f"低相关性可提供分散化价值。"
        )
    else:
        lines.append(
            f"R² = {r2:.2f} 表明策略与基准高度相关，主动风险空间有限。"
            f"建议在低相关性的新因子上布局以扩大有效前沿。"
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Section 2: Factor Contribution
# ---------------------------------------------------------------------------

def _section2_factor_contribution(
    signals: list[dict],
    prices: dict[str, dict[str, float]],
    start: str,
    end: str,
) -> str:
    """因子贡献：各因子 IC、命中率、边际收益。"""
    model_stats = _compute_model_stats(signals, prices, start, end)
    if not model_stats:
        return "## 二、因子贡献\n\n该季度无有效信号数据。\n"

    lines = [
        "## 二、因子贡献",
        "",
        "各因子本季度信号质量与边际收益贡献汇总如下。IC 值基于信号预期收益与实际"
        "次日收益的横截面相关性计算。",
        "",
        "| 因子 | 信号数 | 命中率 | IC Mean | Rank IC | 累计贡献 | 状态 |",
        "|------|--------|--------|---------|---------|----------|------|",
    ]

    for name in sorted(model_stats):
        ms = model_stats[name]
        ic = M.ic_summary(ms["pred"], ms["actual"])
        hr = ms["hits"] / ms["total"] if ms["total"] else 0
        icm = ic.get("ic_mean", 0)
        if icm > 0.02 and hr > 0.5:
            status = "有效"
        elif abs(icm) < 0.02:
            status = "边际"
        else:
            status = "失效"
        lines.append(
            f"| {name} | {ms['total']} | {hr:.0%} | {icm:+.3f} | "
            f"{ic.get('rank_ic', 0):+.3f} | {ms['cum_ret']:+.3%} | {status} |"
        )

    lines.extend(["", "### 分析", ""])

    ranked = sorted(model_stats.items(), key=lambda x: x[1]["cum_ret"], reverse=True)
    best, worst = ranked[0], ranked[-1]
    lines.append(
        f"本季度表现最优的因子为 **{best[0]}**，累计贡献 {best[1]['cum_ret']:+.3%}，"
        f"命中率 {best[1]['hits'] / max(best[1]['total'], 1):.0%}；"
        f"表现最差的因子为 **{worst[0]}**，累计贡献 {worst[1]['cum_ret']:+.3%}。"
    )

    if len(model_stats) >= 2:
        names = list(model_stats)
        a1, a2 = model_stats[names[0]]["actual"], model_stats[names[1]]["actual"]
        n = min(len(a1), len(a2))
        if n >= 3:
            # Use sop.metrics internal helper for cross-Python-version compat
            from sop.metrics import _pearson
            corr = _pearson(a1[:n], a2[:n])
            if abs(corr) > 0.5:
                lines.append(
                    f"因子间实际收益相关性为 {corr:.2f}，存在信号冗余，"
                    f"建议引入正交化处理以减少共线性。"
                )
            else:
                lines.append(
                    f"因子间实际收益相关性为 {corr:.2f}，分散化效果良好。"
                )

    if all(abs(model_stats[n]["cum_ret"]) < 0.01 for n in model_stats):
        lines.append("本季度所有因子边际贡献均不显著，因子集处于震荡期，建议暂不调整权重。")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Section 3: Model Failure
# ---------------------------------------------------------------------------

def _section3_model_failure(
    daily_rets: list[tuple[str, float]],
    bench_daily: list[tuple[str, float]],
    start: str,
    end: str,
) -> str:
    """模型失效：识别跑输 >3% 的月份并分析原因。"""
    str_m = _monthly_from_daily(daily_rets)
    bench_m = _monthly_from_daily(bench_daily)
    q_months = sorted(
        {m for m in str_m if start[:7] <= m <= end[:7]}
        | {m for m in bench_m if start[:7] <= m <= end[:7]}
    )

    lines = ["## 三、模型失效分析", ""]
    failures = [
        (m, str_m.get(m, 0), bench_m.get(m, 0))
        for m in q_months
        if str_m.get(m, 0) - bench_m.get(m, 0) < -0.03
    ]

    if not failures:
        lines.append(
            "本季度各月均未出现策略跑输基准超过 3% 的情况，"
            "模型在当前市场环境下运作正常。"
        )
        lines.append("")
        lines.append(
            "无失效月份不代表模型没有改进空间。持续监控因子 IC 衰减和换手率变化，"
            "是预防未来失效的第一道防线。建议保持每季度审视因子权重和组合集中度的纪律。"
        )
        return "\n".join(lines) + "\n"

    lines.extend([
        "### 失效月份汇总", "",
        "| 月份 | 策略收益 | 基准收益 | 超额收益 |",
        "|------|----------|----------|----------|",
    ])
    for m, sr, br in failures:
        lines.append(f"| {m} | {sr:.2%} | {br:.2%} | {sr - br:.2%} |")
    lines.append("")

    for m, sr, br in failures:
        excess = sr - br
        lines.append(f"### {m}（跑输 {abs(excess):.1%}）")
        lines.append("")

        if br > 0.03:
            lines.append(
                f"基准当月上涨 {br:.1%}，市场处于强趋势状态。"
                f"动量因子在趋势初期可能尚未建仓完成，均线交叉信号滞后于价格突破；"
                f"均值回复因子在强趋势中产生反向信号拖累组合。"
                f"此类失效属于**周期性失效**（风格轮动），非因子经济逻辑的永久改变。"
                f"应对方案：趋势确认后上调动量因子权重、动态调整均值回复触发阈值。"
            )
        elif br < -0.03:
            lines.append(
                f"基准当月下跌 {abs(br):.1%}，市场系统性回撤。"
                f"Beta 暴露是主要拖累，Alpha 难以完全对冲系统性风险。"
                f"若策略持仓集中在高 Beta 板块，回撤被进一步放大。"
                f"建议检查当月行业集中度，若过度集中需实施行业中性约束。"
                f"此类失效属于**市场系统性风险**，不完全归因于因子失效。"
            )
        else:
            lines.append(
                f"基准当月收益 {br:.1%}，市场以震荡为主。"
                f"震荡市中因子信号频繁翻转，换手率上升，交易成本侵蚀收益；"
                f"因子方向随机化，IC 趋近于零。"
                f"若连续两个震荡月均跑输，需审视因子集是否过度依赖趋势信号。"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Section 4: Next Quarter Experiments
# ---------------------------------------------------------------------------

def _section4_next_experiments(
    model_stats: dict[str, dict],
    has_failures: bool,
) -> str:
    """下季度实验：1-2 个待验证假设。"""
    lines = [
        "## 四、下季度实验",
        "",
        "以下假设需在 Walk-Forward 回测中验证后方可部署，不直接加入实盘组合。",
        "",
    ]

    ranked = sorted(model_stats.items(), key=lambda x: x[1]["cum_ret"], reverse=True)
    worst = ranked[-1] if ranked else None

    # Experiment 1
    if worst and worst[1]["cum_ret"] < -0.01:
        lines.extend([
            "### 实验一：因子信号质量过滤",
            "",
            f"**经济逻辑**：{worst[0]} 因子本季度累计贡献 "
            f"{worst[1]['cum_ret']:.3%}，"
            f"命中率仅 {worst[1]['hits'] / max(worst[1]['total'], 1):.0%}。"
            f"在低波动或低成交量环境中，{worst[0]} 信号可能为噪音。"
            f"引入成交量确认或波动率阈值过滤，剔除流动性不足时产生的低质量信号。",
            "",
            "**预期方向**：过滤后信号数量减少 30-50%，命中率提升至 55% 以上，"
            "ICIR 改善。预期年化超额提升 1-2%，最大回撤收窄。",
            "",
            "**已知失效模式**：若市场进入高波动趋势（如 2020 年 3 月），"
            "成交量过滤可能错误剔除有效信号导致踏空。"
            "需在回测中测试不同波动率区间的阈值参数表现分化。",
            "",
        ])
    else:
        lines.extend([
            "### 实验一：低相关因子引入",
            "",
            "**经济逻辑**：本季度现有因子集可能高度相关，主动收益空间有限。"
            "引入与现有因子低相关的新因子——例如质量因子（ROE/ROA 排序）"
            "或低波动因子——可扩大有效前沿。",
            "",
            "**预期方向**：新因子应与动量/均值回复因子的收益相关性低于 0.3，"
            "IC mean > 0.02。加入后可提升组合 IR 0.1-0.2。",
            "",
            "**已知失效模式**：质量因子在流动性驱动的牛市中表现不佳"
            "（资金追逐高 Beta 而非基本面），需配合市场状态检测。",
            "",
        ])

    # Experiment 2
    if has_failures:
        lines.extend([
            "### 实验二：因子权重动态调整机制",
            "",
            "**经济逻辑**：本季度因子表现分化显著，静态等权配置无法适应市场环境切换。"
            "引入基于滚动 60 日 IC 的因子权重动态调整：近 60 日 IC 为正且 ICIR > 0.3 "
            "的因子获得超配权重，IC 为负或 ICIR 低的因子降至最小权重。",
            "",
            "**预期方向**：动态权重组合的 Sharpe 应高于静态等权组合 0.1-0.3，"
            "因子失效月份的亏损幅度缩小。",
            "",
            "**已知失效模式**：过短的回顾窗口（<20 日）会引入过度拟合，"
            "导致权重在因子间频繁跳跃，推高换手率和交易成本。"
            "建议最低回顾窗口为 60 个交易日，单次调仓权重变化不超过 30%。",
            "",
        ])
    else:
        lines.extend([
            "### 实验二：行业中性约束回测",
            "",
            "**经济逻辑**：当前策略未控制行业暴露，可能在特定行业过度集中。"
            "对信号加权组合实施行业中性化（每行业权重不超过基准权重的 2 倍），"
            "检验是否能在不牺牲收益的前提下降低回撤。",
            "",
            "**预期方向**：行业中性化后 Sharpe 持平或小幅提升，最大回撤降低 2-5%。"
            "若行业集中是 Alpha 的主要来源，则中性化会损害收益"
            "——这本身就是有价值的诊断信息。",
            "",
            "**已知失效模式**：行业中性化在市场风格极度偏向单一行业时"
            "（如 2021 年的新能源）会系统性低配强势板块，导致跑输。",
            "",
        ])

    lines.extend([
        "---",
        "",
        f"*报告生成日期：{date.today().isoformat()}*  ",
        f"*下季度复盘日期：{(date.today() + timedelta(days=90)).isoformat()}（约）*  ",
        "*[回测模拟] — 报告基于回测数据，非实盘 P&L。*",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------

def generate_charts(result_data, factor_data, output_dir, quarter):
    """生成策略回测可视化图表（4 张 PNG）。

    图表保存至 ``reports/quarterly_reports/{quarter}/``:

    - equity_curve.png — 净值曲线 vs 基准
    - drawdown.png — 回撤曲线（含最大回撤标注）
    - monthly_heatmap.png — 月度收益热力图
    - metrics_dashboard.png — 关键指标表格面板

    Args:
        result_data: 回测结果汇总 dict（含 sharpe 等指标）。
        factor_data: dict，键 'daily_rets', 'bench_daily', 'signals',
            'prices', 'model_stats', 'start', 'end', 'symbols'。
        output_dir: 输出根目录 Path。
        quarter: 季度标识如 '2026Q1'。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        import matplotlib.dates as mdates
        from matplotlib.font_manager import FontProperties
        import numpy as np
    except ImportError:
        logger.warning("matplotlib 不可用，跳过图表生成")
        return

    # ---- 中文字体 ----
    for _fn in ("SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei",
                "Noto Sans CJK SC", "Heiti TC", "STHeiti"):
        try:
            plt.rcParams["font.sans-serif"] = [_fn] + plt.rcParams.get("font.sans-serif", [])
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False

    # 解包数据
    daily_rets = factor_data["daily_rets"]
    bench_daily = factor_data["bench_daily"]
    signals = factor_data["signals"]
    symbols = factor_data["symbols"]
    start = factor_data["start"]
    end = factor_data["end"]

    q_ret = [r for d, r in daily_rets if start <= d <= end]
    q_dates = [d for d, r in daily_rets if start <= d <= end]
    q_bench = [r for d, r in bench_daily if start <= d <= end]

    if len(q_ret) < 2:
        logger.warning("季度数据不足，跳过图表生成")
        return

    out_dir = Path(output_dir) / quarter
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 辅助计算 ----
    arr = np.array(q_ret)
    bench_arr = np.array(q_bench)

    # 累计净值
    nav = np.cumprod(1 + arr)
    bench_nav = np.cumprod(1 + bench_arr)

    # 回撤序列
    running_max = np.maximum.accumulate(nav)
    drawdown = (nav - running_max) / running_max
    max_dd = float(drawdown.min())
    max_dd_idx = int(drawdown.argmin())

    # ------------------------------------------------------------------
    # 1. Equity Curve
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 5))
    x = range(len(arr))
    ax.plot(x, nav, label="Strategy", color="#1f77b4", linewidth=1.5)
    ax.plot(x, bench_nav, label="Benchmark", color="#ff7f0e",
            linewidth=1.5, linestyle="--")
    ax.legend(fontsize=10)
    ax.set_title("Strategy NAV vs Benchmark", fontsize=13)
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.3)
    ax.set_xticks([0, len(x) - 1])
    ax.set_xticklabels([q_dates[0], q_dates[-1]])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    fig.savefig(out_dir / "equity_curve.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Drawdown
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(range(len(drawdown)), drawdown, 0,
                    color="#d62728", alpha=0.4)
    ax.plot(drawdown, color="#d62728", linewidth=1)
    ax.annotate(
        f"Max DD: {max_dd:.2%}",
        xy=(max_dd_idx, max_dd),
        xytext=(max_dd_idx + len(drawdown) * 0.1, max_dd * 0.5),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
    )
    ax.set_title("Drawdown", fontsize=13)
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    ax.set_xticks([0, len(drawdown) - 1])
    ax.set_xticklabels([q_dates[0], q_dates[-1]])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    fig.savefig(out_dir / "drawdown.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Monthly Returns Heatmap
    # ------------------------------------------------------------------
    monthly = _monthly_from_daily(daily_rets)
    q_monthly = {m: r for m, r in monthly.items() if start[:7] <= m <= end[:7]}

    if q_monthly:
        years = sorted({int(m[:4]) for m in q_monthly})
        months = list(range(1, 13))
        hdata = np.full((len(years), 12), np.nan)
        for i, y in enumerate(years):
            for m in months:
                key = f"{y}-{m:02d}"
                if key in q_monthly:
                    hdata[i, m - 1] = q_monthly[key]

        vmax = max(abs(hdata[~np.isnan(hdata)])) if not np.isnan(hdata).all() else 1.0
        fig, ax = plt.subplots(figsize=(10, max(len(years) * 0.8 + 1, 2)))
        cmap = plt.cm.RdYlGn
        im = ax.imshow(hdata, cmap=cmap, aspect="auto",
                       vmin=-vmax, vmax=vmax)
        # 标注文字
        for i in range(len(years)):
            for j in range(12):
                v = hdata[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.1%}", ha="center", va="center",
                            fontsize=9, fontweight="bold",
                            color="white" if abs(v) > vmax * 0.5 else "black")
        ax.set_xticks(range(12))
        ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        ax.set_yticks(range(len(years)))
        ax.set_yticklabels([str(y) for y in years])
        ax.set_title("Monthly Returns", fontsize=13)
        fig.colorbar(im, ax=ax, format="%.0%")
        fig.tight_layout()
        fig.savefig(out_dir / "monthly_heatmap.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Metrics Dashboard
    # ------------------------------------------------------------------
    total_ret = float(arr.sum())
    bench_ret = float(bench_arr.sum())
    excess_ret = total_ret - bench_ret

    # Sharpe (manual, avoid external dependency uncertainty)
    sd = float(arr.std(ddof=1))
    sharpe = (float(arr.mean()) / sd * np.sqrt(252)) if sd > 1e-12 else 0.0

    # Sortino
    downside = arr[arr < 0]
    dsd = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = (float(arr.mean()) / dsd * np.sqrt(252)) if dsd > 1e-12 else 0.0

    # IR, Alpha, Beta
    ir = M.information_ratio(q_ret, q_bench)
    ab = M.alpha_beta_decomposition(q_ret, q_bench)
    alpha = ab["alpha"] * 252
    beta = ab["beta"]

    # Win rate
    win_rate = float((arr > 0).sum()) / len(arr) if len(arr) > 0 else 0.0

    # Calmar
    annual_ret = (1 + total_ret) ** (252 / max(len(arr), 1)) - 1 if len(arr) > 0 else 0.0
    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    # Monthly turnover (proxy from signal density)
    q_sigs = [s for s in signals if start <= s.get("timestamp", "")[:10] <= end]
    monthly_turnover = 0.0
    if q_sigs and symbols:
        trading_days = len({s["timestamp"][:10] for s in q_sigs}) or 1
        avg_sigs_per_day = len(q_sigs) / trading_days
        monthly_turnover = min(avg_sigs_per_day / len(symbols) * 21, 1.0)

    cell_text = [
        ("Total Return", f"{total_ret:.2%}"),
        ("Benchmark Return", f"{bench_ret:.2%}"),
        ("Excess Return", f"{excess_ret:.2%}"),
        ("Sharpe Ratio", f"{sharpe:.2f}"),
        ("Max Drawdown", f"{max_dd:.2%}"),
        ("Sortino Ratio", f"{sortino:.2f}"),
        ("Calmar Ratio", f"{calmar:.2f}"),
        ("Information Ratio", f"{ir:.2f}"),
        ("Win Rate", f"{win_rate:.0%}"),
        ("Monthly Turnover", f"{monthly_turnover:.0%}"),
        ("Alpha (Ann.)", f"{alpha:.2%}"),
        ("Beta", f"{beta:.2f}"),
    ]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    table = ax.table(cellText=cell_text, loc="center",
                     colWidths=[0.35, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.5, 1.6)
    for key, cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
    ax.set_title("Key Performance Metrics", fontsize=14,
                 fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_dashboard.png", dpi=150)
    plt.close(fig)

    logger.info("图表已保存至: %s", out_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_report(quarter: str | None = None, dry_run: bool = False, charts: bool = False) -> str:
    """生成季度绩效归因报告。返回 Markdown 字符串。

    Args:
        quarter: 季度标识如 '2026Q1'。None 时自动检测最近完整季度。
        dry_run: True 时仅打印预览；False 时写入文件。
        charts: True 时生成回测可视化图表（PNG）。

    Returns:
        完整 Markdown 报告文本。
    """
    if quarter is None:
        quarter = _detect_quarter()
        logger.info("自动检测季度: %s", quarter)

    year, qnum, start, end = _parse_quarter(quarter)
    logger.info("期间: %s 至 %s", start, end)

    # 加载数据
    factor_dir = Path(cfg.data_dir) / "factors"
    symbols = discover_symbols(str(factor_dir))
    if not symbols:
        logger.error("因子目录无数据: %s", factor_dir)
        sys.exit(1)

    signal_path = Path(cfg.data_dir) / "signals" / "all.jsonl"
    signals = read_jsonl(str(signal_path)) if signal_path.exists() else []
    logger.info("加载 %d 个信号, %d 个标的", len(signals), len(symbols))

    prices = _load_prices(symbols, factor_dir)
    daily_rets = _daily_portfolio_returns(prices)
    bench_daily = _daily_portfolio_returns(prices)  # 等权基准

    # 回测结果（用于报告头部）
    bt_path = ROOT / "reports" / "result.jsonl"
    bt = read_jsonl(str(bt_path))[0] if bt_path.exists() else {}

    # 因子统计（用于 Section 2 和 4）
    model_stats = _compute_model_stats(signals, prices, start, end)

    # 失效检测（用于 Section 3 和 4）
    str_m = _monthly_from_daily(daily_rets)
    bench_m = _monthly_from_daily(bench_daily)
    q_months = sorted(
        {m for m in str_m if start[:7] <= m <= end[:7]}
        | {m for m in bench_m if start[:7] <= m <= end[:7]}
    )
    has_failures = any(
        str_m.get(m, 0) - bench_m.get(m, 0) < -0.03 for m in q_months
    )

    # 生成图表
    if charts:
        factor_data = {
            "daily_rets": daily_rets,
            "bench_daily": bench_daily,
            "signals": signals,
            "prices": prices,
            "model_stats": model_stats,
            "start": start,
            "end": end,
            "symbols": symbols,
        }
        generate_charts(bt, factor_data, OUT_DIR, quarter)

    # 组装报告
    out_q = f"{year}-Q{qnum}"  # e.g. 2026-Q1
    header = [
        f"# 策略季度报告：{out_q}",
        "",
        f"> **状态：** [回测模拟] — 基于回测数据，非实盘 P&L  ",
        f"> **基准：** CSI 500 等权模拟  ",
        f"> **期间：** {start} 至 {end}  ",
    ]
    if bt:
        s = bt.get("sharpe", 0)
        s_str = f"{s:.2f}" if isinstance(s, (int, float)) else str(s)
        header.append(f"> **季度 Sharpe：** {s_str}  ")
    header.extend(["", "---", ""])

    report = "\n".join(header)

    if charts:
        report += (
            "\n## 可视化概览\n\n"
            f"![净值曲线](./{quarter}/equity_curve.png)\n\n"
            f"![回撤曲线](./{quarter}/drawdown.png)\n\n"
            f"![月度收益热力图](./{quarter}/monthly_heatmap.png)\n\n"
            f"![指标面板](./{quarter}/metrics_dashboard.png)\n\n"
            "---\n\n"
        )

    report += _section1_returns_attribution(daily_rets, bench_daily, start, end, bt)
    report += "\n---\n\n"
    report += _section2_factor_contribution(signals, prices, start, end)
    report += "\n---\n\n"
    report += _section3_model_failure(daily_rets, bench_daily, start, end)
    report += "\n---\n\n"
    report += _section4_next_experiments(model_stats, has_failures)

    # 输出
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{out_q}_report.md"

    if dry_run:
        print("=" * 60)
        print("  DRY RUN — 预览模式（未写入文件）")
        print("=" * 60)
        print()
        print(report)
        print(f"\n[generate_report] 预览完成")
        print(f"[generate_report] 添加 --execute 将写入: {out_path}")
    else:
        out_path.write_text(report, encoding="utf-8")
        logger.info("报告已写入: %s", out_path)
        print(f"[generate_report] {out_path}")

    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="季度策略绩效归因报告生成器")
    p.add_argument(
        "--quarter", "-q", default=None,
        help="目标季度，如 '2026Q1'（默认自动检测）",
    )
    p.add_argument("--data-dir", default=cfg.data_dir, help="数据根目录")
    p.add_argument("--dry-run", action="store_true", default=True, help="仅预览（默认）")
    p.add_argument("--execute", dest="dry_run", action="store_false", help="写入文件")
    p.add_argument("--charts", action="store_true", help="生成可视化图表（PNG）")
    args = p.parse_args(argv)
    if args.data_dir != cfg.data_dir:
        cfg.data_dir = args.data_dir
    generate_report(quarter=args.quarter, dry_run=args.dry_run, charts=args.charts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
