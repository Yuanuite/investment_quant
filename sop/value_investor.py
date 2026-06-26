"""定投/价投风险评估工具 —— 纯函数，零新增依赖。

对应三大模块：
  1. 底层资产质量（ROE稳定性、股息率、资产负债率）
  2. 估值水位（PE/PB 历史百分位）
  3. 持仓心理压力（极端回撤）
"""
from __future__ import annotations
import statistics
from sop.schemas import FundamentalRow


def roe_stability(rows: list[FundamentalRow], min_years: int = 3) -> dict:
    """计算 ROE 的长期稳定性指标。

    返回:
      avg_roe: 平均 ROE
      std_roe: ROE 标准差（越小越稳定）
      cv_roe: std/avg（变异系数，< 0.5 视为稳定）
      below_15_count: ROE < 15% 的季度数
      fiscal_years: 覆盖的财政年数
      verdict: "stable" | "volatile" | "insufficient_data"
    """
    valid = [r for r in rows if r.roe != 0.0 and r.report_period]
    if len(valid) < min_years * 2:  # 半年报+年报 = 每年至少2个数据点
        return {"avg_roe": 0, "std_roe": 0, "cv_roe": 0,
                "below_15_count": 0, "fiscal_years": 0, "verdict": "insufficient_data"}

    roes = [r.roe for r in valid]
    avg = statistics.mean(roes)
    std = statistics.stdev(roes) if len(roes) > 1 else 0.0
    cv = std / avg if avg > 0 else float("inf")
    below_15 = sum(1 for r in roes if r < 15)

    # 计算覆盖财年数（去重 report_period 年份）
    years = len({r.report_period[:4] for r in valid if r.report_period})

    verdict = "stable" if (cv < 0.5 and avg >= 15 and years >= min_years) else "volatile"
    return {"avg_roe": round(avg, 2), "std_roe": round(std, 2),
            "cv_roe": round(cv, 3), "below_15_count": below_15,
            "fiscal_years": years, "verdict": verdict}


def valuation_percentile(values: list[float], current: float) -> dict:
    """计算当前估值在历史序列中的百分位。

    返回:
      percentile: 0-100，值越低越便宜
      rank: 当前值在序列中的排名（从低到高）
      n: 样本数
      zone: "undervalued" (<30) | "fair" (30-70) | "overvalued" (>70)
    """
    if not values or current <= 0:
        return {"percentile": 50, "rank": 0, "n": 0, "zone": "unknown"}
    sorted_vals = sorted(values)
    rank = sum(1 for v in sorted_vals if v < current)
    pct = round(rank / len(sorted_vals) * 100, 1)
    zone = "undervalued" if pct < 30 else ("overvalued" if pct > 70 else "fair")
    return {"percentile": pct, "rank": rank, "n": len(sorted_vals), "zone": zone}


def valuation_check(fund_rows: list[FundamentalRow]) -> dict:
    """对一只股票做完整的估值水位检查。

    返回: PE百分位 + PB百分位 + 建议仓位倾向
    """
    pes = [r.pe_ttm for r in fund_rows if r.pe_ttm > 0]
    pbs = [r.pb for r in fund_rows if r.pb > 0]
    current_row = fund_rows[-1] if fund_rows else None

    pe_pct = valuation_percentile(pes, current_row.pe_ttm) if current_row and pes else {}
    pb_pct = valuation_percentile(pbs, current_row.pb) if current_row and pbs else {}

    # 综合估值信号：两个百分位都低才 overweight
    pe_zone = pe_pct.get("zone", "unknown")
    pb_zone = pb_pct.get("zone", "unknown")
    if pe_zone == "undervalued" and pb_zone == "undervalued":
        bias = "overweight"  # 双击低估 → 加大定投
    elif pe_zone == "overvalued" and pb_zone == "overvalued":
        bias = "underweight"  # 双击高估 → 减少或止盈
    else:
        bias = "neutral"

    return {
        "symbol": current_row.symbol if current_row else "",
        "current_pe": round(current_row.pe_ttm, 2) if current_row else 0,
        "current_pb": round(current_row.pb, 2) if current_row else 0,
        "pe_percentile": pe_pct,
        "pb_percentile": pb_pct,
        "position_bias": bias,
    }


def max_stress_test(equity_curve: list[float], timestamps: list[str] = None) -> dict:
    """持仓心理压力测试：回答'如果跌了 X%，我能扛住吗？'

    返回:
      worst_drawdown: 历史上最大回撤百分比
      worst_month_return: 最差单月收益
      worst_quarter_return: 最差单季收益
      stress_score: 压力评分 0-100（越高越痛苦）
    """
    if len(equity_curve) < 2:
        return {"worst_drawdown": 0, "worst_month_return": 0,
                "worst_quarter_return": 0, "stress_score": 0}

    # 最大回撤
    peak = equity_curve[0]
    max_dd = 0.0
    for v in equity_curve:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    # 滚动最差月/季收益（如果有时间戳）
    worst_month = 0.0
    worst_quarter = 0.0
    if timestamps and len(timestamps) == len(equity_curve):
        month_ret = {}
        for eq, ts in zip(equity_curve, timestamps):
            m = ts[:7]
            month_ret.setdefault(m, []).append(eq)
        for eqs in month_ret.values():
            if len(eqs) >= 2 and eqs[0] > 0:
                r = (eqs[-1] - eqs[0]) / eqs[0]
                worst_month = min(worst_month, r)
        # 季度: 连续3个月的窗口
        sorted_months = sorted(month_ret.items())
        for i in range(len(sorted_months) - 2):
            start_eq = sorted_months[i][1][0]
            end_eq = sorted_months[i + 2][1][-1]
            if start_eq > 0:
                worst_quarter = min(worst_quarter, (end_eq - start_eq) / start_eq)

    # 压力评分：回撤越大 → 评分越高 → 越痛苦
    stress = min(100, max_dd * 200)  # 50%回撤 = 100分

    return {
        "worst_drawdown": round(max_dd, 4),
        "worst_month_return": round(worst_month, 4),
        "worst_quarter_return": round(worst_quarter, 4),
        "stress_score": round(stress, 0),
    }


# ---------------------------------------------------------------------------
# 价值投资纯函数 —— 分层决策 Layer 1 门控
# ---------------------------------------------------------------------------

def fcf_quality_check(rows: list[FundamentalRow], min_years: int = 5) -> dict:
    """检查自由现金流质量：连续 FCF 为正年数 + FCF/NI 比率。

    从 FundamentalRow.extra 读取 fcf 和 net_income 字段。
    返回:
      passed: 是否通过硬门槛
      fcf_positive_years: 连续 FCF > 0 的年数（取最近）
      fcf_ni_ratio_avg: 平均 FCF/NI 比率
      reason: 未通过原因
    """
    valid = [r for r in rows
             if r.extra.get("fcf", 0) != 0 or r.extra.get("net_income", 0) != 0]
    if len(valid) < min_years:
        return {"passed": False, "fcf_positive_years": len(valid),
                "fcf_ni_ratio_avg": 0.0, "reason": "数据不足"}

    # 按年份聚合（取每年最后一条记录）
    year_data: dict[str, dict] = {}
    for r in valid:
        y = r.report_period[:4] if r.report_period else r.timestamp[:4]
        year_data[y] = {"fcf": r.extra.get("fcf", 0),
                        "net_income": r.extra.get("net_income", 0)}

    ratios = []
    positive_years = 0
    for y in sorted(year_data.keys(), reverse=True)[:min_years]:
        fcf = year_data[y]["fcf"]
        ni = year_data[y]["net_income"]
        if fcf > 0:
            positive_years += 1
        if ni > 0:
            ratios.append(fcf / ni)

    passed = positive_years >= min_years
    avg_ratio = statistics.mean(ratios) if ratios else 0.0
    reason = "" if passed else f"连续FCF为正年数({positive_years})< 要求({min_years})"
    return {"passed": passed, "fcf_positive_years": positive_years,
            "fcf_ni_ratio_avg": round(avg_ratio, 3), "reason": reason}


def graham_index(pe: float, bond_yield: float = 0.028) -> dict:
    """格雷厄姆指数：盈利收益率 / 无风险利率。

    Graham = (1/PE) / bond_yield
    > 2.0 → 深度低估; 1.0-2.0 → 合理; < 1.0 → 高估
    """
    if pe <= 0 or bond_yield <= 0:
        return {"graham": 0.0, "earnings_yield": 0.0, "verdict": "unknown"}
    earnings_yield = 1.0 / pe
    graham = earnings_yield / bond_yield
    verdict = "undervalued" if graham > 2.0 else ("overvalued" if graham < 1.0 else "fair")
    return {"graham": round(graham, 2), "earnings_yield": round(earnings_yield, 4),
            "verdict": verdict}


def dividend_check(rows: list[FundamentalRow], min_years: int = 3) -> dict:
    """检查分红稳定性：连续分红年数 + 平均派息率。

    从 FundamentalRow.extra 读取 dividend_per_share 字段。
    返回:
      passed: 是否通过硬门槛
      consecutive_years: 连续 dividend > 0 的年数
      avg_payout_ratio: 平均派息率
      reason: 未通过原因
    """
    # 按年份聚合最近 > 0 的分红记录
    year_div: dict[str, float] = {}
    for r in rows:
        dps = r.extra.get("dividend_per_share", 0)
        if dps > 0:
            y = r.report_period[:4] if r.report_period else r.timestamp[:4]
            year_div[y] = dps

    sorted_years = sorted(year_div.keys(), reverse=True)
    consecutive = 0
    for i, y in enumerate(sorted_years):
        if i == 0 or (int(sorted_years[i - 1]) - int(y) == 1):
            consecutive += 1
        else:
            break

    passed = consecutive >= min_years
    avg_payout = statistics.mean(year_div.values()) if year_div else 0.0
    reason = "" if passed else f"连续分红年数({consecutive})< 要求({min_years})"
    return {"passed": passed, "consecutive_years": consecutive,
            "avg_payout_ratio": round(avg_payout, 4), "reason": reason}
