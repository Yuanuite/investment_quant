# 📊 Investment Quant

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**可验证、可重复、可扩展的个人量化研究框架。** A 股中低频量化，分层决策架构——价值/质量因子做第一层筛选，量价因子做第二层择时。

> 🎯 投资组合是实证研究项目：提出可检验假设 → 学术级严谨性回测验证 → 最小人工成本执行 → 像写论文一样迭代。

## 🚀 快速开始

```bash
git clone https://github.com/Yuanuite/investment_quant.git
cd investment_quant
pip install pandas baostock mplfinance

# 一键运行全管线（使用已有数据）
python scripts/03_features.py && python scripts/04_signals.py && \
python scripts/05_risk.py && python scripts/06_backtest.py && \
python scripts/07_walkforward.py && python scripts/08_experiment.py

# 生成交互式 HTML 回测报告
python scripts/generate_web_report.py
open reports/backtest_viewer.html
```

> 📈 在线查看：[yuanuite.github.io/investment_quant](https://yuanuite.github.io/investment_quant)（部署后生效）

## 🏗️ 项目架构

```
investment_quant/
├── sop/                     # 核心定义层（纯函数，零副作用）
│   ├── config.py            #   Dataclass + YAML 双模式配置
│   ├── schemas.py           #   14 个 dataclass + JSONL/Parquet I/O
│   ├── metrics.py           #   绩效指标（Sharpe/Sortino/Calmar/IR 等）
│   ├── calendar.py          #   A 股交易日历
│   ├── factor_processing.py #   去极值/标准化/行业中性化
│   ├── value_investor.py    #   价值投资工具（ROE稳定性/估值分位/格雷厄姆指数）
│   ├── commission.py        #   交易成本模型（佣金 + 滑点）
│   ├── dividend.py          #   分红除权处理
│   ├── bias_detection.py    #   前视偏差 + 幸存者偏差自动检测
│   └── ...
├── alphas/                  # Alpha 模型（可插拔）
│   ├── base.py              #   BaseAlpha 抽象接口
│   ├── momentum.py          #   SMA 金叉/死叉
│   ├── mean_reversion.py    #   布林带回归
│   ├── fundamental.py       #   价值/质量因子（ValueGateAlpha, ValuationQuantileAlpha 等）
│   ├── tree_alpha.py        #   树模型 ML Alpha
│   └── aggregator.py        #   信号融合引擎
├── risk/                    # 风控门控链
│   ├── __init__.py          #   PositionSizer, MaxPositionsGuard, MaxDrawdownGuard
│   └── execution_guards.py  #   涨跌停/停牌/退市/T+1 执行层守卫
├── src/                     # 数据获取层
│   └── data_fetcher.py      #   BaoStock K线 + Tushare 财务
├── scripts/                 # 8 步管线 + 辅助脚本
│   ├── 01_fetch.py          #   数据获取
│   ├── 02_clean.py          #   数据清洗
│   ├── 03_features.py       #   因子计算
│   ├── 04_signals.py        #   分层决策信号（价值门控 → 候选池 → 量价择时）
│   ├── 05_risk.py           #   动态仓位风控（gold/silver/none 分层上限）
│   ├── 06_backtest.py       #   事件驱动回测
│   ├── 07_walkforward.py    #   滚动窗口验证
│   ├── 08_experiment.py     #   实验追踪
│   ├── generate_web_report.py  #  交互式 HTML 报告
│   ├── generate_report.py   #   季度归因报告
│   └── pseudo_forward_report.py  #  伪前瞻性实验 + K线可视化
├── .claude/skills/          # 6 个 Claude Code Skill
├── config.yaml              # 用户配置
├── tests/                   # 10 个测试文件
└── reports/docs/            # GitHub Pages 部署
```

## 📋 8 步管线

```
01_fetch     → data/raw/*.parquet         数据获取（BaoStock + Tushare）
02_clean     → data/clean/*.parquet       数据清洗（异常值/缺失值/ST过滤）
03_features  → data/factors/*.parquet     因子计算 + 基本面数据合并
04_signals   → data/signals/all.jsonl     分层决策：价值门控 → 候选池 → 量价择时
05_risk      → data/approved/*.jsonl      动态仓位上限 + 风控链审批
06_backtest  → reports/result.parquet     事件驱动回测 + 基准对比
07_walkforward → reports/walkforward.parquet  滚动窗口 OOS 验证
08_experiment → reports/experiments.jsonl 实验记录 + 横向对比
```

## 🧩 分层决策架构（v2 核心特性）

```
Layer 1 — 价值/质量门控（月度刷新）
  ValueGateAlpha + ValuationQuantileAlpha + QualityCompositeAlpha
  → 输出可投候选池 {symbol: "gold"|"silver"}
  → 硬门槛: 5年FCF为正 / ROE>15% / 连续分红

Layer 2 — 日K量价择时（每日）
  仅候选池内标的 → MomentumAlpha + MeanReversionAlpha
  → 停牌/涨跌停交叉检查

05_risk — 动态仓位上限
  gold → 15% | silver → 10% | none → 5%
```

## ✨ 功能特性

- 📈 **交互式 HTML 回测报告** — 净值曲线/回撤/月度热力/接受标准/年度分类，中英切换，日期范围自由拖拽
- 🔬 **伪前瞻性实验** — 训练/测试集分离，K线买卖点标注可视化
- 🛡️ **6 项接受标准** — Sharpe>1.0 / MaxDD<15% / 超额>0 / IR>0.5 / 年度跑赢>60% / OOS覆盖熊市
- 📊 **基准对比** — 策略 vs 等权组合基准，超额收益/Alpha/Beta/IR/Tracking Error 全量指标
- 🧪 **Walk-Forward 验证** — 滚动窗口 + IC 衰减追踪，防过拟合黄金标准
- 🤖 **6 个 Claude Code Skill** — 自然语言驱动数据探索/因子研究/回测/交易表生成/季度复盘

## 🔧 配置

编辑 `config.yaml`：

```yaml
backtest:
  start_date: "2020-01-01"
  end_date: "2025-12-31"
  initial_cash: 1000000.0
  rebalance_frequency: monthly
  benchmark: "sh.000300"      # CSI 300

value:                         # 价值因子参数
  pe_percentile_low: 0.30
  pe_percentile_high: 0.70
  roe_min_5y: 0.15
  tier_gold_max_pct: 0.15
  tier_silver_max_pct: 0.10

alpha_weights:                 # 因子权重
  momentum: 1.0
  value_gate: 1.5
  quality_composite: 1.0
```

## 📖 Claude Code Skills

| Skill | 触发方式 | 作用 |
|--------|---------|------|
| `tushare` | "看看茅台最近走势" | 自然语言数据探索 |
| `data-pipeline` | "跑数据管线" | 月度数据拉取→清洗→快照 |
| `factor-research` | "研究因子" | 假设模板 → 实现 → IC验证 |
| `backtest` | "跑回测" | 全管线 + 接受标准逐项勾选 |
| `trade-sheet` | "生成交易表" | 信号→持仓差异→调仓清单 |
| `quarterly-review` | "季度复盘" | 4节学术摘要归因报告 |

## 🧪 测试

```bash
python -m unittest discover tests -v    # 全部 10 个测试文件
python -m unittest tests.test_metrics   # 仅指标计算测试
```

## 📄 许可证

MIT © 2026

---

> 💡 **投资哲学**：偏好资本保全而非激进回报。无高频交易，无券商API。简单、可重复优于微小的绩效提升。
