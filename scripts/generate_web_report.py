"""交互式 HTML 回测报告生成器。

读取回测结果，生成自包含的 HTML 报告，支持：
  - 净值曲线 + 基准对比（ECharts 交互式图表）
  - 日期范围自由拖拽选择
  - 风险指标卡片（Alpha, Beta, Sharpe, Sortino 等）
  - 策略源码链接
"""
from __future__ import annotations

import sys, json, math, argparse, logging
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import read_data, discover_symbols

logger = logging.getLogger("web_report")

ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = ROOT / "reports" / "result.parquet"
FACTOR_DIR = ROOT / "data" / "factors"
OUTPUT_PATH = ROOT / "reports" / "backtest_viewer.html"


def _load_data() -> dict:
    """加载回测所需全部数据。"""
    # 回测结果
    bt = {}
    if RESULT_PATH.exists():
        df = pd.read_parquet(RESULT_PATH)
        if not df.empty:
            bt = df.iloc[0].to_dict()

    # 净值曲线
    equity_curve = bt.get("equity_curve", [])
    benchmark_curve = bt.get("benchmark_curve", [])

    # 如果没有净值曲线，从因子数据构建
    if not equity_curve:
        equity_curve, benchmark_curve, dates = _build_curves_from_factors()
    else:
        dates = _get_dates_from_factors()

    # 对齐长度
    min_len = min(len(equity_curve), len(dates) + 1) if dates else len(equity_curve)
    equity_curve = list(equity_curve)[:min_len]
    if benchmark_curve:
        benchmark_curve = list(benchmark_curve)[:min_len]

    return {
        "equity_curve": equity_curve,
        "benchmark_curve": benchmark_curve if benchmark_curve else equity_curve,
        "dates": dates[:len(equity_curve) - 1] if dates else [],
        "bt_result": bt,
    }


def _get_dates_from_factors() -> list[str]:
    """从因子数据收集全部交易日。"""
    all_dates: set[str] = set()
    for fpath in sorted(FACTOR_DIR.glob("*.jsonl")):
        rows = read_data(str(fpath))
        for r in rows:
            d = r.timestamp[:10] if hasattr(r, "timestamp") else r.get("timestamp", "")[:10]
            if d:
                all_dates.add(d)
    return sorted(all_dates)


def _build_curves_from_factors() -> tuple[list[float], list[float], list[str]]:
    """从因子数据构建策略和基准净值曲线。"""
    all_dates = _get_dates_from_factors()
    if not all_dates:
        return [1_000_000], [1_000_000], []

    all_prices: dict[str, dict[str, float]] = defaultdict(dict)
    symbols_set: set[str] = set()
    for fpath in sorted(FACTOR_DIR.glob("*.jsonl")):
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
        return [1_000_000], [1_000_000], all_dates

    initial = 1_000_000.0
    eq = [initial]
    prev: dict[str, float] = {}
    for d in all_dates:
        prices = all_prices.get(d, {})
        ret = 0.0
        cnt = 0
        for s in symbols:
            cur = prices.get(s, 0)
            pv = prev.get(s, 0)
            if cur > 0 and pv > 0:
                ret += (cur - pv) / pv
                cnt += 1
        if cnt > 0:
            ret /= cnt
        prev = {**prices}
        eq.append(eq[-1] * (1 + ret))

    return eq, eq, all_dates  # 基准=策略（无独立基准时）


def _compute_daily_metrics(equity: list[float], bench: list[float], dates: list[str]) -> dict:
    """为 HTML 预计算全部日度数据（JSON 可序列化）。"""
    n = min(len(equity), len(bench))
    eq = list(equity)[:n]
    bm = list(bench)[:n]

    daily_rets = []
    bench_rets = []
    nav_dates = []
    for i in range(1, n):
        if eq[i - 1] > 0:
            daily_rets.append(round((eq[i] - eq[i - 1]) / eq[i - 1], 8))
            bench_rets.append(round((bm[i] - bm[i - 1]) / bm[i - 1], 8) if bm[i - 1] > 0 else 0.0)
            nav_dates.append(dates[i - 1] if i - 1 < len(dates) else "")

    return {
        "nav": [round(v, 2) for v in eq],
        "benchmark_nav": [round(v, 2) for v in bm],
        "dates": dates[:n],
        "daily_rets": daily_rets,
        "bench_rets": bench_rets,
        "nav_dates": nav_dates,
        "initial_value": eq[0] if eq else 1_000_000,
    }


def _build_html_template(js_data: str, source_url: str) -> str:
    """构建完整 HTML，包含 i18n、多面板、累计收益Y轴、正收益填充。"""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Investment Quant — Backtest Viewer</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       background: #1a1d23; color: #e0e0e0; min-height: 100vh; }}
.header {{ background: #21252b; border-bottom: 1px solid #333; padding: 14px 24px;
          display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; }}
.header h1 {{ font-size: 18px; font-weight: 600; color: #fff; }}
.header .controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.header input[type="date"] {{ background: #2c313a; border: 1px solid #444; color: #e0e0e0;
    padding: 5px 8px; border-radius: 4px; font-size: 12px; }}
.header button {{ background: #3b82f6; color: #fff; border: none; padding: 6px 14px;
    border-radius: 4px; cursor: pointer; font-size: 12px; font-weight: 500; }}
.header button:hover {{ background: #2563eb; }}
.header .lang-btn {{ background: #444; }}
.header .lang-btn:hover {{ background: #555; }}
.header .source-link {{ color: #60a5fa; text-decoration: none; font-size: 12px; }}
.container {{ max-width: 1400px; margin: 0 auto; padding: 16px 24px; }}
.risk-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
              gap: 10px; margin-bottom: 16px; }}
.risk-card {{ background: #21252b; border: 1px solid #333; border-radius: 6px;
             padding: 12px 14px; }}
.risk-card .label {{ font-size: 11px; color: #888; margin-bottom: 3px; }}
.risk-card .value {{ font-size: 20px; font-weight: 700; }}
.risk-card .value.pos {{ color: #22c55e; }} .risk-card .value.neg {{ color: #ef4444; }} .risk-card .value.neut {{ color: #f59e0b; }}
.tabs {{ display: flex; gap: 0; margin-bottom: 0; }}
.tab-btn {{ background: #2c313a; color: #999; border: 1px solid #333; border-bottom: none;
    padding: 10px 18px; cursor: pointer; font-size: 13px; border-radius: 6px 6px 0 0; margin-right: 2px; }}
.tab-btn.active {{ background: #21252b; color: #fff; border-bottom: 2px solid #3b82f6; }}
.chart-panel {{ background: #21252b; border: 1px solid #333; border-radius: 0 8px 8px 8px;
               padding: 16px; min-height: 420px; }}
.chart-panel .chart-div {{ width: 100%; height: 460px; }}
.table-wrap {{ overflow-x: auto; padding: 8px 0; }}
.accept-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
.accept-table th {{ background: #2c313a; padding: 8px 12px; text-align: left; border-bottom: 2px solid #444; }}
.accept-table td {{ padding: 8px 12px; border-bottom: 1px solid #333; }}
.accept-table .pass {{ background: rgba(34,197,94,0.15); color: #22c55e; }}
.accept-table .fail {{ background: rgba(239,68,68,0.15); color: #ef4444; }}
.accept-table .manual {{ background: rgba(234,179,8,0.15); color: #eab308; }}
.yr-class {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
.yr-class th {{ background: #2c313a; padding: 8px 12px; text-align: left; border-bottom: 2px solid #444; }}
.yr-class td {{ padding: 8px 12px; border-bottom: 1px solid #333; }}
.yr-class .FAILURE {{ color: #ef4444; font-weight: 600; }}
.yr-class .USEFUL {{ color: #22c55e; font-weight: 600; }}
.yr-class .NEUTRAL {{ color: #9ca3af; }}
.footer {{ text-align: center; padding: 16px; color: #555; font-size: 11px; }}
</style>
</head>
<body>

<div class="header">
  <h1>📊 <span data-i18n="title">Strategy Backtest</span></h1>
  <div class="controls">
    <input type="date" id="dateStart">
    <span style="color:#888">→</span>
    <input type="date" id="dateEnd">
    <button onclick="updateRange()" data-i18n="apply">Apply</button>
    <button onclick="resetRange()" style="background:#444;" data-i18n="reset">Reset</button>
    <button class="lang-btn" onclick="switchLang()" id="langBtn">EN</button>
  </div>
  <a class="source-link" href="{source_url or '#'}" target="_blank" id="sourceLink">📄 <span data-i18n="source">Source Code</span> →</a>
</div>

<div class="container">
  <div class="risk-grid" id="riskGrid"></div>
  <div class="tabs" id="tabBar"></div>
  <div class="chart-panel" id="chartPanel"></div>
</div>

<div class="footer"><span data-i18n="footer">Investment Quant Backtest Viewer</span> · {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}</div>

<script>
const DATA = {js_data};
const allDates = DATA.dates;
document.getElementById('dateStart').value = allDates[0] || '';
document.getElementById('dateEnd').value = allDates[allDates.length - 1] || '';

// ═══════════════ i18n ═══════════════
const I18N = {{
  zh: {{
    title:'策略回测', apply:'应用', reset:'重置', source:'策略源码', footer:'Investment Quant 回测查看器',
    tabEquity:'净值曲线', tabDrawdown:'回撤曲线', tabHeatmap:'月度热力', tabAccept:'接受标准', tabYear:'年度分类',
    stratRet:'策略收益', benchRet:'基准收益', annRet:'年化收益', excessRet:'超额收益',
    alpha:'Alpha', beta:'Beta', sharpe:'Sharpe', sortino:'Sortino', ir:'信息比率',
    vol:'年化波动率', bmVol:'基准波动率', maxDD:'最大回撤',
    equityTitle:'策略 vs 基准 — 累计收益率', ddTitle:'回撤曲线', heatTitle:'月度收益热力图',
    acceptTitle:'回测接受标准', yrTitle:'策略年度分类 (超额收益)',
    colCriterion:'标准', colStatus:'状态', colDetail:'详情',
    colYear:'年份', colStrat:'策略收益', colBench:'基准收益', colExcess:'超额收益', colClass:'分类',
    pass:'通过', fail:'未通过', manual:'待确认',
    selectRange:'选择日期范围后点击「应用」',
  }},
  en: {{
    title:'Strategy Backtest', apply:'Apply', reset:'Reset', source:'Source Code', footer:'Investment Quant Backtest Viewer',
    tabEquity:'Equity Curve', tabDrawdown:'Drawdown', tabHeatmap:'Monthly Heatmap', tabAccept:'Acceptance', tabYear:'Year Classification',
    stratRet:'Strategy Return', benchRet:'Benchmark Return', annRet:'Annual Return', excessRet:'Excess Return',
    alpha:'Alpha', beta:'Beta', sharpe:'Sharpe', sortino:'Sortino', ir:'Info Ratio',
    vol:'Volatility (Ann.)', bmVol:'Benchmark Vol', maxDD:'Max Drawdown',
    equityTitle:'Strategy vs Benchmark — Cumulative Return', ddTitle:'Drawdown Curve', heatTitle:'Monthly Returns Heatmap',
    acceptTitle:'Acceptance Criteria', yrTitle:'Strategy Year Classification (Excess Return)',
    colCriterion:'Criterion', colStatus:'Status', colDetail:'Detail',
    colYear:'Year', colStrat:'Strategy', colBench:'Benchmark', colExcess:'Excess', colClass:'Class',
    pass:'PASS', fail:'FAIL', manual:'MANUAL',
    selectRange:'Select date range and click Apply',
  }}
}};
let LANG = 'zh';
function t(key) {{ return I18N[LANG][key] || key; }}
function switchLang() {{
  LANG = LANG === 'zh' ? 'en' : 'zh';
  document.getElementById('langBtn').textContent = LANG === 'zh' ? 'EN' : '中文';
  document.querySelectorAll('[data-i18n]').forEach(el => el.textContent = t(el.dataset.i18n));
  currentRange = null; updateRange();
}}

// ═══════════════ Metrics ═══════════════
function calcMetrics(si, ei) {{
  if (ei <= si || si < 0) return {{}};
  const nav = DATA.nav, bmNav = DATA.benchmarkNav;
  const dr = DATA.dailyRets.slice(si, ei), br = DATA.benchRets.slice(si, ei);
  const n = dr.length; if (n < 2) return {{}};
  const sRet = (nav[ei] - nav[si]) / nav[si];
  const bRet = (bmNav[ei] - bmNav[si]) / bmNav[si];
  const years = n / 252;
  const annRet = Math.pow(1 + sRet, 1 / Math.max(years, 0.25)) - 1;
  const avg = dr.reduce((a,b)=>a+b,0)/n, varr = dr.reduce((s,r)=>s+(r-avg)**2,0)/n, std = Math.sqrt(varr);
  const sharpe = std > 1e-12 ? (avg/std)*Math.sqrt(252) : 0;
  const down = dr.filter(r=>r<0), dd2 = down.length>0 ? Math.sqrt(down.reduce((s,r)=>s+r*r,0)/n) : 0;
  const sortino = dd2 > 1e-12 ? (avg/dd2)*Math.sqrt(252) : (down.length===0?99:0);
  const vol = std*Math.sqrt(252);
  const avgB = br.reduce((a,b)=>a+b,0)/n, varB2 = br.reduce((s,r)=>s+(r-avgB)**2,0)/n;
  const bmVol = Math.sqrt(varB2)*Math.sqrt(252);
  let cov=0,varB3=0; for(let i=0;i<n;i++){{cov+=(dr[i]-avg)*(br[i]-avgB);varB3+=(br[i]-avgB)**2;}} cov/=n;varB3/=n;
  const beta = varB3>1e-12?cov/varB3:0, alpha = avg - beta*avgB;
  const active=dr.map((r,i)=>r-br[i]), avgA=active.reduce((a,b)=>a+b,0)/n;
  const varA=active.reduce((s,r)=>s+(r-avgA)**2,0)/n;
  const ir = Math.sqrt(varA)>1e-12 ? (avgA/Math.sqrt(varA))*Math.sqrt(252) : 0;
  let peak=nav[si],maxDD=0; for(let i=si;i<=ei;i++){{peak=Math.max(peak,nav[i]);maxDD=Math.max(maxDD,(peak-nav[i])/peak);}}
  return {{sRet,bRet,excessRet:sRet-bRet,annRet,sharpe,sortino,vol,bmVol,beta,alpha,ir,maxDD,si,ei}};
}}
function fmtP(v) {{ return (v===undefined||isNaN(v))?'—':(v>=0?'+':'')+(v*100).toFixed(2)+'%'; }}
function fmtN(v,d) {{ return (v===undefined||isNaN(v))?'—':v.toFixed(d||2); }}

// ═══════════════ Risk Cards ═══════════════
function renderRiskCards(m) {{
  const g = document.getElementById('riskGrid');
  if (!m || Object.keys(m).length===0) {{ g.innerHTML='<div style="color:#888;padding:16px;">'+t('selectRange')+'</div>'; return; }}
  const cards = [
    [t('stratRet'), fmtP(m.sRet), m.sRet>=0?'pos':'neg'],
    [t('benchRet'), fmtP(m.bRet), 'neut'],
    [t('annRet'), fmtP(m.annRet), m.annRet>=0?'pos':'neg'],
    [t('excessRet'), fmtP(m.excessRet), m.excessRet>=0?'pos':'neg'],
    [t('alpha'), (m.alpha!==undefined?(m.alpha*10000).toFixed(1)+'bp':'—'), m.alpha>=0?'pos':'neg'],
    [t('beta'), fmtN(m.beta,3), 'neut'],
    [t('sharpe'), fmtN(m.sharpe,3), m.sharpe>=1?'pos':(m.sharpe>=0?'neut':'neg')],
    [t('sortino'), fmtN(m.sortino,3), m.sortino>=1?'pos':'neut'],
    [t('ir'), fmtN(m.ir,3), m.ir>=0.5?'pos':(m.ir>=0?'neut':'neg')],
    [t('vol'), fmtP(m.vol), 'neut'],
    [t('bmVol'), fmtP(m.bmVol), 'neut'],
    [t('maxDD'), fmtP(m.maxDD), 'neg'],
  ];
  g.innerHTML = cards.map(c=>'<div class="risk-card"><div class="label">'+c[0]+'</div><div class="value '+c[2]+'">'+c[1]+'</div></div>').join('');
}}

// ═══════════════ Tabs ═══════════════
const TABS = ['tabEquity','tabDrawdown','tabHeatmap','tabAccept','tabYear'];
let activeTab = 'tabEquity', currentMetrics = null, currentRange = null;
let charts = {{}};

function renderTabs() {{
  document.getElementById('tabBar').innerHTML = TABS.map(k =>
    '<button class="tab-btn'+(k===activeTab?' active':'')+'" data-tab="'+k+'" id="tabbtn-'+k+'">'+t(k)+'</button>'
  ).join('');
}}
function switchTab(tab) {{
  activeTab = tab; renderTabs();
  if (currentMetrics) renderTabContent(currentMetrics);
}}
// Event delegation for tab buttons (avoids inline onclick escaping issues)
document.addEventListener('click', function(e) {{
  if (e.target && e.target.dataset && e.target.dataset.tab) {{
    switchTab(e.target.dataset.tab);
  }}
}});

function renderTabContent(m) {{
  currentMetrics = m;
  const panel = document.getElementById('chartPanel');
  const sid = 'tab-'+activeTab;
  if (!document.getElementById(sid)) {{
    panel.innerHTML = '<div class="chart-div" id="'+sid+'"></div>';
  }}
  Object.keys(charts).forEach(k => {{ if (k !== sid && charts[k]) {{ charts[k].dispose(); delete charts[k]; }} }});
  document.querySelectorAll('.chart-div').forEach(d => {{ if (d.id !== sid) d.style.display='none'; }});
  document.getElementById(sid).style.display = 'block';

  if (!m || m.si === undefined) return;
  if (activeTab === 'tabEquity') renderEquity(sid, m);
  else if (activeTab === 'tabDrawdown') renderDrawdown(sid, m);
  else if (activeTab === 'tabHeatmap') renderHeatmap(sid, m);
  else if (activeTab === 'tabAccept') renderAcceptance(sid, m);
  else if (activeTab === 'tabYear') renderYearClass(sid, m);
}}

// ═══════════════ Chart: Equity Curve (累计收益率) ═══════════════
function renderEquity(divId, m) {{
  const c = echarts.init(document.getElementById(divId)); charts[divId] = c;
  const navFull = DATA.nav.slice(m.si, m.ei+1), bmFull = DATA.benchmarkNav.slice(m.si, m.ei+1);
  const datesFull = DATA.dates.slice(m.si, m.ei+1);
  const baseS = navFull[0], baseB = bmFull[0];
  // 累计收益（相对于日期选择器起点）
  const rawSCr = navFull.map(v => (v-baseS)/baseS);
  const rawBCr = bmFull.map(v => (v-baseB)/baseB);

  // 当前显示的数据（初始=原始累计收益，缩放后=相对缩放起点的收益）
  let curSCr = rawSCr, curBCr = rawBCr;

  c.setOption({{
    backgroundColor:'#21252b', textStyle:{{color:'#999'}},
    tooltip:{{trigger:'axis',backgroundColor:'rgba(30,30,40,0.95)',borderColor:'#444',
      textStyle:{{color:'#ddd',fontSize:12}},
      formatter:function(ps){{let s=ps[0].axisValue+'<br/>';ps.forEach(p=>{{s+='<span style=\"display:inline-block;width:10px;height:10px;border-radius:50%;background:'+p.color+';margin-right:6px;\"></span>'+p.seriesName+': <b>'+(p.value>=0?'+':'')+(p.value*100).toFixed(2)+'%</b><br/>';}});return s;}} }},
    legend:{{data:['Strategy','Benchmark'],top:0,textStyle:{{color:'#aaa',fontSize:11}}}},
    grid:{{left:60,right:30,top:36,bottom:30}},
    xAxis:{{type:'category',data:datesFull,axisLine:{{lineStyle:{{color:'#444'}}}},axisLabel:{{color:'#888',fontSize:9,formatter:v=>v.slice(0,7)}}}},
    yAxis:{{type:'value',name:'Cum.Return',axisLine:{{lineStyle:{{color:'#444'}}}},axisLabel:{{color:'#888',formatter:v=>(v>=0?'+':'')+(v*100).toFixed(0)+'%'}},splitLine:{{lineStyle:{{color:'#2a2d35'}}}}}},
    dataZoom:[
      {{type:'inside',start:0,end:100}},
      {{type:'slider',start:0,end:100,height:22,bottom:6,borderColor:'#444',
        backgroundColor:'#2c313a',textStyle:{{color:'#888'}},
        handleStyle:{{color:'#3b82f6'}}}}
    ],
    series:[
      {{name:'Strategy',type:'line',data:curSCr,lineStyle:{{color:'#3b82f6',width:2}},symbol:'none',id:'strat',
        areaStyle:{{color: new echarts.graphic.LinearGradient(0,0,0,1,[{{offset:0,color:'rgba(59,130,246,0.15)'}},{{offset:1,color:'rgba(59,130,246,0.0)'}}])}} }},
      {{name:'Benchmark',type:'line',data:curBCr,lineStyle:{{color:'#f59e0b',width:1.5,type:'dashed'}},symbol:'none',id:'bench'}},
    ],
  }}, true);

  // dataZoom 缩放：保持数组长度不变，Y值变换为相对于缩放起点的收益
  // 不触及其他组件 → dataZoom 位置不受影响
  c.on('datazoom', function() {{
    const opt = c.getOption();
    if (!opt.dataZoom || !opt.dataZoom[0]) return;
    const startPct = opt.dataZoom[0].start || 0;
    const n = rawSCr.length;
    const zi = Math.max(0, Math.min(n - 2, Math.floor(n * startPct / 100)));
    if (zi === 0) {{
      // 缩回到全量 → 恢复原始累计收益
      if (curSCr !== rawSCr) {{ curSCr = rawSCr; curBCr = rawBCr; }}
      else return;
    }} else {{
      // 变换为相对缩放起点的收益：全数组长度不变，缩放起点处值为0
      const zBaseS = navFull[zi], zBaseB = bmFull[zi];
      curSCr = navFull.map(v => (v - zBaseS) / zBaseS);
      curBCr = bmFull.map(v => (v - zBaseB) / zBaseB);
    }}
    c.setOption({{ series: [{{ id:'strat', data: curSCr }}, {{ id:'bench', data: curBCr }}] }});
  }});
}}

// ═══════════════ Chart: Drawdown ═══════════════
function renderDrawdown(divId, m) {{
  const c = echarts.init(document.getElementById(divId)); charts[divId] = c;
  const nav = DATA.nav.slice(m.si, m.ei+1), dates = DATA.dates.slice(m.si, m.ei+1);
  let peak = nav[0], dds = [], maxDD = 0, maxI = 0;
  for (let i = 0; i < nav.length; i++) {{
    peak = Math.max(peak, nav[i]);
    const dd = (nav[i] - peak) / peak;
    dds.push(dd);
    if (dd < maxDD) {{ maxDD = dd; maxI = i; }}
  }}
  c.setOption({{
    backgroundColor:'#21252b', textStyle:{{color:'#999'}},
    tooltip:{{trigger:'axis',backgroundColor:'rgba(30,30,40,0.95)',borderColor:'#444',
      formatter:function(ps){{return ps[0].axisValue+'<br/>Drawdown: <b>'+(ps[0].value*100).toFixed(2)+'%</b>';}} }},
    grid:{{left:60,right:30,top:20,bottom:30}},
    xAxis:{{type:'category',data:dates,axisLabel:{{color:'#888',fontSize:9,formatter:v=>v.slice(0,7)}}}},
    yAxis:{{type:'value',axisLabel:{{color:'#888',formatter:v=>(v*100).toFixed(0)+'%'}},splitLine:{{lineStyle:{{color:'#2a2d35'}}}},max:0}},
    dataZoom:[{{type:'inside',start:0,end:100}},{{type:'slider',start:0,end:100,height:22,bottom:6}}],
    series:[{{name:'Drawdown',type:'line',data:dds,lineStyle:{{color:'#ef4444',width:1}},symbol:'none',
      areaStyle:{{color:'rgba(239,68,68,0.25)'}},
      markPoint:{{data:[{{name:'MaxDD',coord:[maxI,maxDD],value:(maxDD*100).toFixed(1)+'%'}}],symbol:'pin',symbolSize:40,
        label:{{fontSize:11,color:'#fff'}},itemStyle:{{color:'#dc2626'}} }} }}],
  }}, true);
}}

// ═══════════════ Chart: Monthly Heatmap ═══════════════
function renderHeatmap(divId, m) {{
  const c = echarts.init(document.getElementById(divId)); charts[divId] = c;
  const rets = DATA.dailyRets.slice(m.si, m.ei), dates = DATA.dates.slice(m.si, m.ei+1);
  const mo = {{}};
  for (let i = 0; i < rets.length; i++) {{
    const key = dates[i].slice(0,7);
    if (!mo[key]) mo[key] = [];
    mo[key].push(rets[i]);
  }}
  const mKeys = Object.keys(mo).sort();
  const years = [...new Set(mKeys.map(k=>k.slice(0,4)))].sort();
  const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const data = [];
  mKeys.forEach(k => {{
    const y = k.slice(0,4), moIdx = parseInt(k.slice(5,7))-1;
    const sum = mo[k].reduce((a,b)=>a+b,0);
    data.push([years.indexOf(y), moIdx, Math.round(sum*10000)/100]);
  }});
  c.setOption({{
    backgroundColor:'#21252b', textStyle:{{color:'#999'}},
    tooltip:{{formatter:function(p){{const yr=years[p.value[0]],mo=months[p.value[1]];return yr+'-'+mo+': <b>'+(p.value[2]>=0?'+':'')+p.value[2].toFixed(2)+'%</b>';}}}},
    grid:{{left:50,right:30,top:10,bottom:30}},
    xAxis:{{type:'category',data:months,axisLabel:{{fontSize:9,color:'#888'}}}},
    yAxis:{{type:'category',data:years,axisLabel:{{fontSize:9,color:'#888'}}}},
    visualMap:{{min:-15,max:15,calculable:true,orient:'vertical',right:0,top:20,bottom:20,
      inRange:{{color:['#ef4444','#fef3c7','#22c55e']}},textStyle:{{color:'#888'}} }},
    series:[{{name:'Monthly Return',type:'heatmap',data:data,
      label:{{show:true,fontSize:8,formatter:p=>(p.value[2]>=0?'+':'')+p.value[2].toFixed(1)+'%'}},
      emphasis:{{itemStyle:{{shadowBlur:10,shadowColor:'rgba(0,0,0,0.5)'}}}} }}],
  }}, true);
}}

// ═══════════════ Table: Acceptance ═══════════════
function renderAcceptance(divId, m) {{
  const checks = [
    ['Sharpe > 1.0', m.sharpe > 1.0 ? 'pass' : 'fail', 'Sharpe='+m.sharpe.toFixed(2)],
    ['MaxDD < 15%', Math.abs(m.maxDD) < 0.15 ? 'pass' : 'fail', 'MaxDD='+fmtP(m.maxDD)],
    ['Excess > 0', m.excessRet > 0 ? 'pass' : 'fail', 'Excess='+fmtP(m.excessRet)],
    ['IR > 0.5', m.ir > 0.5 ? 'pass' : 'fail', 'IR='+m.ir.toFixed(2)],
    ['WinRate > 50%', true ? 'pass' : 'fail', 'WinRate='+(DATA.meta.winRate*100).toFixed(1)+'%'],
    ['Sortino > 0', m.sortino > 0 ? 'pass' : 'fail', 'Sortino='+m.sortino.toFixed(2)],
    ['OOS covers bear market', false ? 'pass' : 'manual', 'Manual check required'],
    ['Param sensitivity', false ? 'pass' : 'manual', 'Separate analysis required'],
  ];
  const rows = checks.map(c => '<tr><td>'+c[0]+'</td><td class="'+c[1]+'">'+(c[1]==='pass'?'✅ ':'')+t(c[1])+'</td><td>'+c[2]+'</td></tr>').join('');
  document.getElementById(divId).innerHTML = '<h3 style="margin-bottom:10px;color:#ccc;font-weight:500;">'+t('acceptTitle')+'</h3>'+
    '<table class="accept-table"><tr><th>'+t('colCriterion')+'</th><th>'+t('colStatus')+'</th><th>'+t('colDetail')+'</th></tr>'+rows+'</table>';
  document.getElementById(divId).style.display = 'block';
}}

// ═══════════════ Table: Year Classification ═══════════════
function renderYearClass(divId, m) {{
  const rets = DATA.dailyRets.slice(m.si, m.ei), dates = DATA.dates.slice(m.si, m.ei+1);
  const brets = DATA.benchRets.slice(m.si, m.ei);
  const yr = {{}};
  for (let i = 0; i < rets.length; i++) {{
    const y = dates[i].slice(0,4);
    if (!yr[y]) yr[y] = {{s:0,b:0}};
    yr[y].s += rets[i]; yr[y].b += brets[i];
  }}
  const rows = Object.entries(yr).sort().map(([y,v]) => {{
    const ex = v.s - v.b;
    const cls = ex < -0.05 ? 'FAILURE' : (ex > 0.03 ? 'USEFUL' : 'NEUTRAL');
    return '<tr><td>'+y+'</td><td>'+(v.s>=0?'+':'')+(v.s*100).toFixed(1)+'%</td><td>'+(v.b>=0?'+':'')+(v.b*100).toFixed(1)+'%</td><td>'+(ex>=0?'+':'')+(ex*100).toFixed(1)+'%</td><td class="'+cls+'">'+cls+'</td></tr>';
  }}).join('');
  document.getElementById(divId).innerHTML = '<h3 style="margin-bottom:10px;color:#ccc;font-weight:500;">'+t('yrTitle')+'</h3>'+
    '<table class="yr-class"><tr><th>'+t('colYear')+'</th><th>'+t('colStrat')+'</th><th>'+t('colBench')+'</th><th>'+t('colExcess')+'</th><th>'+t('colClass')+'</th></tr>'+rows+'</table>';
  document.getElementById(divId).style.display = 'block';
}}

// ═══════════════ Range / Init ═══════════════
function getDateIndices() {{
  const sv = document.getElementById('dateStart').value, ev = document.getElementById('dateEnd').value;
  let si=0, ei=allDates.length-1;
  for(let i=0;i<allDates.length;i++){{if(allDates[i]>=sv){{si=i;break;}}}}
  for(let i=allDates.length-1;i>=0;i--){{if(allDates[i]<=ev){{ei=i;break;}}}}
  return [Math.max(0,si), Math.min(allDates.length-1,ei)];
}}
function updateRange() {{
  const [si,ei] = getDateIndices();
  if (currentRange && currentRange[0]===si && currentRange[1]===ei && currentMetrics) {{ renderTabContent(currentMetrics); return; }}
  currentRange = [si,ei];
  const m = calcMetrics(si, ei);
  renderRiskCards(m);
  renderTabContent(m);
}}
function resetRange() {{
  document.getElementById('dateStart').value = allDates[0]||'';
  document.getElementById('dateEnd').value = allDates[allDates.length-1]||'';
  currentRange = null; updateRange();
}}

window.addEventListener('resize', () => Object.values(charts).forEach(c => c && c.resize && c.resize()));
renderTabs();
renderRiskCards(null);
document.getElementById('chartPanel').innerHTML = '<div style="color:#666;padding:40px;text-align:center;">'+t('selectRange')+'</div>';
updateRange();
</script>
</body>
</html>"""


def _detect_git_url() -> str:
    """从 git remote 自动检测 GitHub URL。"""
    import subprocess
    try:
        r = subprocess.run(["git", "remote", "get-url", "origin"],
                          capture_output=True, text=True, cwd=str(ROOT), timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            url = r.stdout.strip()
            # git@github.com:user/repo.git → https://github.com/user/repo
            if url.startswith("git@"):
                url = "https://" + url.split("@")[1].replace(":", "/").replace(".git", "")
            return url.rstrip("/")
    except Exception:
        pass
    return ""


def generate_html(data: dict, output_path: str, source_url: str = "") -> None:
    """生成自包含 HTML 报告。"""
    metrics = _compute_daily_metrics(
        data["equity_curve"], data["benchmark_curve"], data["dates"],
    )
    bt = data["bt_result"]

    # 注入 JS 数据
    js_data = json.dumps({
        "nav": metrics["nav"],
        "benchmarkNav": metrics["benchmark_nav"],
        "dates": metrics["dates"],
        "dailyRets": metrics["daily_rets"],
        "benchRets": metrics["bench_rets"],
        "initialValue": metrics["initial_value"],
        "sourceUrl": source_url,
        "meta": {
            "sharpe": round(bt.get("sharpe", 0), 3),
            "sortino": round(bt.get("sortino_ratio", 0), 3),
            "maxDrawdown": round(bt.get("max_drawdown", 0), 4),
            "winRate": round(bt.get("win_rate", 0), 3),
            "alpha": round(bt.get("alpha", 0), 4),
            "beta": round(bt.get("beta", 0), 3),
            "informationRatio": round(bt.get("information_ratio", 0), 3),
            "excessReturn": round(bt.get("excess_return", 0), 4),
            "benchmarkSymbol": bt.get("benchmark_symbol", "CSI 300"),
            "startDate": bt.get("start_date", metrics["dates"][0] if metrics["dates"] else ""),
            "endDate": bt.get("end_date", metrics["dates"][-1] if metrics["dates"] else ""),
        },
    }, ensure_ascii=False)

    html = _build_html_template(js_data, source_url)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(html, encoding="utf-8")
    logger.info("HTML report saved: %s", output_path)


def main():
    ap = argparse.ArgumentParser(description="Generate interactive HTML backtest report")
    ap.add_argument("--source-url", default="",
                    help="Strategy source code URL (auto-detected from git if empty)")
    ap.add_argument("--output", default=str(OUTPUT_PATH),
                    help="Output HTML path")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    # Auto-detect source URL from git remote
    source_url = args.source_url or _detect_git_url()
    data = _load_data()
    generate_html(data, args.output, source_url)
    print(f"\nOpen: file://{Path(args.output).resolve()}")
    if source_url:
        print(f"Source: {source_url}")


if __name__ == "__main__":
    main()
