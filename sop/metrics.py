"""高级度量指标 —— 纯函数，标准库 + math，零外部依赖。"""
from __future__ import annotations
import math
import statistics


def _mean(x: list[float]) -> float:
    return statistics.mean(x) if x else 0.0


def _stdev(x: list[float]) -> float:
    return statistics.stdev(x) if len(x) > 1 else 0.0


def _cov(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mx, my = _mean(x), _mean(y)
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (n - 1)


def _var(x: list[float]) -> float:
    return _cov(x, x)


def _corr(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return 0.0
    return statistics.correlation(x, y) if hasattr(statistics, "correlation") else _pearson(x, y)


def _pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = _mean(x), _mean(y)
    sx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    sy = math.sqrt(sum((yi - my) ** 2 for yi in y))
    if sx < 1e-15 or sy < 1e-15:
        return 0.0
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (sx * sy)


def _rankdata(values: list[float]) -> list[float]:
    """Average-rank 排名，处理平局。"""
    indexed = sorted(enumerate(values), key=lambda iv: iv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def information_ratio(
    returns: list[float],
    benchmark_returns: list[float],
    periods_per_year: float = 252.0,
) -> float:
    """信息比率：年化主动收益 / 年化主动风险。

    IR = mean(active_returns) / std(active_returns) * sqrt(periods_per_year)
    """
    if len(returns) < 2 or len(returns) != len(benchmark_returns):
        return 0.0
    active = [r - b for r, b in zip(returns, benchmark_returns)]
    sd = _stdev(active)
    return _mean(active) / sd * math.sqrt(periods_per_year) if sd > 1e-15 else 0.0


def ic_summary(
    factor_values: list[float],
    forward_returns: list[float],
) -> dict:
    """横截面 IC 摘要：Pearson IC、Rank IC 与 ICIR。

    返回 dict: ic_mean, ic_std, icir, rank_ic
    - ic_mean: Pearson 相关系数（单期即 IC 本身）
    - ic_std:  单期时为 0（无时间序列变异）
    - icir:    ic_mean / ic_std（单期 None）
    - rank_ic: Spearman 秩相关系数
    """
    n = len(factor_values)
    if n < 3 or len(forward_returns) != n:
        return {"ic_mean": 0.0, "ic_std": 0.0, "icir": None, "rank_ic": 0.0}

    pearson = _pearson(factor_values, forward_returns)

    rank_fv = _rankdata(factor_values)
    rank_fr = _rankdata(forward_returns)
    rank_ic = _pearson(rank_fv, rank_fr)

    return {
        "ic_mean": pearson,
        "ic_std": 0.0,
        "icir": None,
        "rank_ic": rank_ic,
    }


def turnover_summary(
    positions_before: list[float],
    positions_after: list[float],
) -> dict:
    """换手率摘要。

    返回 dict:
    - one_sided: 0.5 * sum(|Δw|)，假设权重和为 1，范围 [0, 1]
    - two_sided: sum(|Δw|)，范围 [0, 2]
    - turnover_pct: one_sided * 100，百分比
    - add_count: 新增标的数（权重从 0 变正）
    - remove_count: 清仓标的数（权重从正变 0）
    """
    if len(positions_before) != len(positions_after):
        return {"one_sided": 0.0, "two_sided": 0.0, "turnover_pct": 0.0,
                "add_count": 0, "remove_count": 0}

    diffs = [abs(a - b) for a, b in zip(positions_before, positions_after)]
    two_sided = sum(diffs)
    one_sided = two_sided / 2.0

    adds = sum(1 for b, a in zip(positions_before, positions_after) if b == 0.0 and a > 1e-12)
    removes = sum(1 for b, a in zip(positions_before, positions_after) if b > 1e-12 and a == 0.0)

    return {
        "one_sided": one_sided,
        "two_sided": two_sided,
        "turnover_pct": one_sided * 100,
        "add_count": adds,
        "remove_count": removes,
    }


def alpha_beta_decomposition(
    strategy_returns: list[float],
    benchmark_returns: list[float],
) -> dict:
    """Alpha/Beta 分解：OLS 回归 strategy ~ benchmark。

    返回 dict: alpha, beta, r_squared
    - alpha: 截距（年化需调用方自行乘以 periods_per_year）
    - beta:  市场暴露
    - r_squared: 拟合优度
    """
    n = len(strategy_returns)
    if n < 3 or len(benchmark_returns) != n:
        return {"alpha": 0.0, "beta": 0.0, "r_squared": 0.0}

    var_b = _var(benchmark_returns)
    if var_b < 1e-15:
        return {"alpha": _mean(strategy_returns), "beta": 0.0, "r_squared": 0.0}

    beta = _cov(strategy_returns, benchmark_returns) / var_b
    alpha = _mean(strategy_returns) - beta * _mean(benchmark_returns)

    # r_squared = 1 - SS_res / SS_tot
    ss_res = sum((s - (alpha + beta * b)) ** 2 for s, b in zip(strategy_returns, benchmark_returns))
    ss_tot = sum((s - _mean(strategy_returns)) ** 2 for s in strategy_returns)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0

    return {"alpha": alpha, "beta": beta, "r_squared": max(r_squared, 0.0)}


def tracking_error(
    returns: list[float],
    benchmark_returns: list[float],
    periods_per_year: float = 252.0,
) -> float:
    """年化跟踪误差：std(active_returns) * sqrt(periods_per_year)。

    跟踪误差衡量策略相对基准的主动偏离程度。值越低，策略越贴近基准。
    """
    if len(returns) < 2 or len(returns) != len(benchmark_returns):
        return 0.0
    active = [r - b for r, b in zip(returns, benchmark_returns)]
    return _stdev(active) * math.sqrt(periods_per_year)


def excess_return(
    strategy_returns: list[float],
    benchmark_returns: list[float],
) -> float:
    """累计超额收益：策略总收益 - 基准总收益。

    简单求和（对数收益近似），精确复利比较应使用净值曲线差值。
    """
    if not strategy_returns or len(strategy_returns) != len(benchmark_returns):
        return 0.0
    return sum(strategy_returns) - sum(benchmark_returns)


def annual_win_rate_vs_benchmark(
    strategy_returns: list[float],
    benchmark_returns: list[float],
    timestamps: list[str],
) -> float:
    """年度跑赢率：策略跑赢基准的日历年份占比（0.0-1.0）。

    按日历年分组累计日收益，统计策略 > 基准的年份数 / 总年份数。
    """
    n = len(strategy_returns)
    if n < 2 or n != len(benchmark_returns) or n != len(timestamps):
        return 0.0

    years: dict[str, tuple[float, float]] = {}
    for i in range(n):
        y = timestamps[i][:4]
        sr, br = years.get(y, (0.0, 0.0))
        years[y] = (sr + strategy_returns[i], br + benchmark_returns[i])

    full_years = [(sr, br) for sr, br in years.values()]
    if not full_years:
        return 0.0

    wins = sum(1 for sr, br in full_years if sr > br)
    return wins / len(full_years)


def sortino_ratio(
    returns: list[float],
    target: float = 0.0,
    periods_per_year: float = 252.0,
) -> float:
    """索提诺比率：超额收益 / 下行波动率，只惩罚下行风险。

    Sortino = (mean(returns) - target) / downside_deviation * sqrt(periods_per_year)
    """
    n = len(returns)
    if n < 2:
        return 0.0

    excess = [r - target for r in returns]
    downside = [e for e in excess if e < 0]
    if not downside:
        return float("inf")

    # 下行偏差使用全体样本的 N 做分母（与 N-1 的差异在金融实务中可忽略）
    dd = math.sqrt(sum(d ** 2 for d in downside) / n)
    return (_mean(returns) - target) / dd * math.sqrt(periods_per_year) if dd > 1e-15 else 0.0


def calmar_ratio(
    returns: list[float],
    max_dd: float,
    periods_per_year: float = 252.0,
) -> float:
    """卡尔玛比率：年化收益率 / |最大回撤|。

    若 max_dd 为 0，返回 0.0。
    """
    if abs(max_dd) < 1e-15 or not returns:
        return 0.0
    ann_return = _mean(returns) * periods_per_year
    return ann_return / abs(max_dd)


def max_drawdown_duration(equity_curve: list[float]) -> int:
    """最大回撤持续期：净值从峰值到恢复之间最长的间隔期数。

    返回持续期（周期数）。若从未创新高，返回序列全长。
    """
    if len(equity_curve) < 2:
        return 0

    peak = equity_curve[0]
    max_dur = 0
    current_dur = 0

    for v in equity_curve:
        if v >= peak:
            peak = v
            max_dur = max(max_dur, current_dur)
            current_dur = 0
        else:
            current_dur += 1

    return max(max_dur, current_dur)


def profit_factor(trades: list[dict]) -> dict:
    """盈亏比分析：平均盈利 / 平均亏损。

    输入 trades: list of {"pnl": float} 每笔交易的盈亏金额（正=盈利，负=亏损）。
    返回 dict: profit_factor, avg_win, avg_loss, win_count, loss_count, total_trades
    - profit_factor = avg_win / |avg_loss|，> 1.5 说明赔率健康
    - 若没有盈利或亏损交易，对应值为 0.0
    """
    wins = [t["pnl"] for t in trades if t.get("pnl", 0) > 0]
    losses = [t["pnl"] for t in trades if t.get("pnl", 0) < 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    pf = avg_win / abs(avg_loss) if avg_loss != 0 else 0.0
    return {
        "profit_factor": pf,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "win_count": len(wins),
        "loss_count": len(losses),
        "total_trades": len(trades),
    }


def yearly_returns(equity_curve: list[float], timestamps: list[str]) -> dict:
    """分年度收益：按日历年分组计算收益率。

    输入:
      equity_curve: 净值序列（与 timestamps 一一对应）
      timestamps: ISO 时间戳列表，如 "2024-01-15T00:00:00"
    返回:
      {"2024": 0.15, "2025": -0.03, ...} 每年收益率
    """
    if len(equity_curve) < 2 or len(equity_curve) != len(timestamps):
        return {}

    # 按年份分组，记录每年第一天和最后一天的净值
    years: dict[str, list[float]] = {}
    for eq, ts in zip(equity_curve, timestamps):
        year = ts[:4]  # extract "2024" from "2024-01-15T00:00:00"
        years.setdefault(year, []).append(eq)

    result = {}
    for year, eqs in sorted(years.items()):
        if len(eqs) >= 2 and eqs[0] > 0:
            result[year] = (eqs[-1] - eqs[0]) / eqs[0]

    return result
