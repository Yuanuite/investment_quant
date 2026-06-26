# Investment Quant — 项目上下文

## 编码原则

三条极简规则，优先级从高到低：

1. **标准库优先** — `pathlib`/`itertools`/`json`/`sqlite3`/`argparse` 能做的，不手写
2. **零外部依赖** — 核心流程仅需 `pandas`，因子全部标准库实现。`sqlite3` 而非 SQLAlchemy，`unittest` 而非 pytest
3. **极致简洁** — 列表推导优先于显式循环，表达式优先于语句块，能一行绝不十行

所有 Python 代码必须包含：类型标注、docstring、logging（不用 print）、I/O 操作的 try/except、`if __name__ == "__main__"` 守卫。

---

## 框架架构总览

### 8 步管线

```
01_fetch      → data/raw/*.jsonl          数据获取（synthetic / baostock / tushare）
02_clean      → data/clean/*.jsonl         数据清洗（异常值、缺失值）
03_features   → data/factors/*.jsonl       因子计算（SMA/RSI/BB/波动率）
04_signals    → data/signals/all.jsonl     Regime感知 + Alpha 聚合信号
05_risk       → data/approved/*.jsonl      风控门控链（仓位/集中度/回撤）
06_backtest   → reports/result.jsonl       事件驱动回测
07_walkforward → reports/walkforward.jsonl  滚动窗口验证（防过拟合）
08_experiment → reports/experiments.jsonl  实验追踪与横向对比
```

每一步独立可跑：读上一步的 JSONL 输出，写自己的 JSONL 输出。中间出错只需重跑失败的步骤。

### 核心模块（20 个 Python 文件，1,200+ 行）

| 层 | 文件 | 行数 | 职责 |
|----|------|------|------|
| **数据** | `src/data_fetcher.py` | 409 | 双源 A 股数据（BaoStock K线 + Tushare 财务），自行计算复权 |
| | `sop/calendar.py` | 124 | A 股交易日历（baostock 获取，降级为周一到周五） |
| **因子** | `sop/factor_processing.py` | 59 | 去极值 / 标准化 / 行业中性化 / 市值中性化（纯函数） |
| **Alpha** | `alphas/base.py` | 16 | BaseAlpha 接口（1 个抽象方法 `generate`） |
| | `alphas/momentum.py` | 31 | SMA 金叉/死叉 |
| | `alphas/mean_reversion.py` | 27 | 布林带回归 |
| | `alphas/aggregator.py` | 125 | Regime×绩效×波动率 加权信号融合 |
| **Regime** | `sop/regime.py` | 54 | 市场状态分类：TRENDING/MEAN_REVERTING/HIGH_VOL/LOW_LIQ |
| **风控** | `risk/__init__.py` | 75 | PositionSizer / MaxPositionsGuard / MaxDrawdownGuard + 风控链 |
| **回测** | `scripts/06_backtest.py` | 132 | 事件驱动撮合引擎 |
| | `scripts/07_walkforward.py` | 132 | 滚动 train/test 窗口（防过拟合黄金标准） |
| **追踪** | `sop/tracker.py` | 64 | 实验记录 + 对比 + best() |
| | `sop/journal.py` | 90 | JSONL 交易日志，按策略汇总 P&L |
| **配置** | `sop/config.py` | 210 | Dataclass + YAML 双模式，A 股默认参数，含 UniverseConfig |
| | `config.yaml` | 52 | 用户配置（标的池、风控参数、复权方式、universe 筛选） |
| **行业** | `sop/industry.py` | 150 | 申万行业 + 概念板块加载/筛选，SectorUniverse 标的池构建 |
| **Schema** | `sop/schemas.py` | 116 | 7 个 dataclass + JSONL/Parquet 读写工具 |

### 6 个 Claude Code Skill

```
tushare ──→ data-pipeline ──→ factor-research ──→ backtest ──→ trade-sheet ──→ quarterly-review
 (探索入口)    (批量入库)         (因子验证)          (回测)       (交易执行)       (复盘归因)
```

| Skill | 触发词 | 对应管线 |
|--------|--------|---------|
| `tushare` | 看走势、查财报、拉数据、估值分析 | 探索研究 → 导出 `data/raw/`（桥接回测管线） |
| `data-pipeline` | 跑数据管线、拉取月度数据 | Step 01 + 扩展（月度快照、质量报告） |
| `factor-research` | 研究因子、因子挖掘 | 假设模板 → BaseAlpha 实现 → 迷你 IC 验证 |
| `backtest` | 跑回测、验证策略 | Steps 04-08（全管线 + 接受标准勾选） |
| `trade-sheet` | 生成交易表、月度再平衡 | Step 04 输出 → 持仓差异 → 调仓清单（默认 dry-run） |
| `quarterly-review` | 季度复盘、归因报告 | 回测记录 + 实盘 P&L → 4 节学术摘要 |

Skill 文件位置：`.claude/skills/<name>/SKILL.md`

---

## 当前状态

- **阶段：** 模块 2（因子挖掘），管线已跑通模拟数据 + A 股真实数据
- **资金规模：** [待填]
- **实盘起始：** 未开始
- **当前因子集：** momentum（SMA 金叉死叉）、mean_reversion（布林带回归）
- **最近季度 Sharpe：** N/A
- **数据源：** BaoStock（K线主力）+ Tushare（财务补充）

---

## 投资哲学

把投资组合当作实证研究项目：对市场因子提出可检验假设 → 用学术级严谨性回测验证 → 每月以最小人工成本执行 → 像写论文一样迭代。偏好资本保全而非激进回报。无高频交易，无券商 API。

---

## 六条铁律

### 1. 禁止过拟合合理化
- 初始部署时因子数 ≤ 5
- 禁止在测试集上调参
- 仅使用 Walk-Forward 验证（禁止前视偏差）
- 若我提议加超过 5 个因子或在看过测试结果后调参，你**必须**明确反对并解释风险

### 2. 区分预测与因果
- 回测中"有效"的因子只是统计关联，不是被证实的因果机制
- 每当因子在回测中表现好，提醒我做压力测试：换一个时间段？换一个样本池？逻辑是否自洽？

### 3. 连续两月跑输 ≠ 模型坏了
- 若我提到模型最近跑输并问是否要调参，先反问："底层经济逻辑变了吗，还是这在预期方差之内？"
- 先做概率分析，再建议任何参数变更

### 4. 执行纪律 > 边际优化
- SOP 的价值在于持续执行。简单、可重复优于微小的绩效提升
- 宁可少赚，不可不执行

### 5. 始终标注数据质量问题
- 任何分析前，提醒检查：样本的幸存者偏差、基本面数据的 point-in-time 正确性（避免前视）、停牌/ST 股票的处理
- 缺失率 > 5% 的字段自动标记

### 6. 代码规范（见编码原则）
- 类型标注 + docstring + logging + try/except + `__main__` 守卫

---

## 因子假设模板

提出新因子时，必须声明三点：

```
(a) 经济逻辑：为什么这个因子应该预测未来收益？
(b) 预期方向：因子值高的股票应该跑赢还是跑输？效应量级预期多大？
(c) 已知失效模式：什么市场环境下这个因子会失效？历史上什么时候失效过？
```

使用 `factor-research` Skill 自动强制执行此模板。

---

## 回测接受标准

任一策略被接受前，必须全部通过（使用 `backtest` Skill 自动勾选）：

- [ ] **Sharpe > 1.0**（年化，扣除 0.15% 单边交易成本后）
- [ ] **最大回撤 < 15%**
- [ ] **IC mean > 0.03** 且 **ICIR > 0.5**（因子有效性）
- [ ] **OOS 覆盖至少一轮熊市**（如 2018 年暴跌、2022 年回撤）
- [ ] **±20% 参数敏感性**：关键参数变动 ±20% 后策略不崩溃
- [ ] **无前视偏差**：所有基本面数据使用 point-in-time 版本

### 回测报告格式（单页摘要表）

| 指标 | 值 |
|------|-----|
| 年化收益 | ...% |
| 年化 Sharpe | ... |
| 最大回撤 | ...% |
| 胜率 | ...% |
| 平均持仓天数 | ... |
| IC Mean | ... |
| ICIR | ... |

---

## 组合构建规则

- **样本池：** CSI 500 或 CSI 800 成分股（流动性过滤）
- **持仓上限：** 15 只
- **加权方式：** 等权或信号加权（每季度我决定）
- **单只上限：** 15%
- **月换手上限：** ≤ 40%（控制交易成本）
- **回撤硬止损：** 20%

---

## 月度 SOP 时间线

```
最后周五收盘后
  → 运行 /trade-sheet Skill（生成信号排序 + 调仓清单）
  → 计算与当前持仓的差异
  → 打印"交易表"：代码 / 操作（买入/卖出/持有）/ 目标权重 / 交易股数
周一开盘前
  → 手动按交易表执行（手机 App 下单）
```

交易表生成脚本**必须有 dry-run 模式**（默认开启，打印预览不写文件）。

---

## 季度复盘模板

每季度末使用 `/quarterly-review` Skill 生成策略季度报告：

1. **收益归因** — Alpha vs. Beta 拆解
2. **因子贡献** — 各因子本季度对收益的贡献
3. **模型失效** — 列出跑输基准 > 3% 的月份及可能原因
4. **下季度实验** — 1-2 个待测试的新因子假设（不直接部署）

基准：CSI 500 全收益指数。风格：每节 200-300 字学术摘要。

---

## 目录结构

```
├── sop/                    # 核心定义
│   ├── schemas.py          # 7 个 dataclass + JSONL I/O
│   ├── config.py           # Dataclass + YAML 双模式配置
│   ├── regime.py           # 市场状态分类引擎
│   ├── factor_processing.py # 去极值/标准化/中性化（纯函数）
│   ├── calendar.py         # A 股交易日历
│   ├── tracker.py          # 实验记录与对比
│   └── journal.py          # JSONL 交易日志
├── alphas/                 # Alpha 模型（可插拔）
│   ├── base.py             # BaseAlpha 接口
│   ├── aggregator.py       # 信号融合引擎（Regime×绩效×波动率）
│   ├── momentum.py         # SMA 金叉/死叉
│   └── mean_reversion.py   # 布林带回归
├── risk/                   # 风控模块
│   └── __init__.py         # PositionSizer + MaxPositions + MaxDrawdown
├── src/                    # 数据层
│   └── data_fetcher.py     # BaoStock K线 + Tushare 财务（自行复权）
├── scripts/                # 8 步管线
│   ├── 01_fetch.py         # 数据获取（synthetic/baostock/tushare）
│   ├── 02_clean.py         # 数据清洗
│   ├── 03_features.py      # 因子计算
│   ├── 04_signals.py       # Regime 感知 + Alpha 聚合
│   ├── 05_risk.py          # 风控门控
│   ├── 06_backtest.py      # 事件驱动回测
│   ├── 07_walkforward.py   # 滚动窗口验证
│   └── 08_experiment.py    # 实验追踪
├── .claude/skills/         # 6 个 Claude Code Skill
│   ├── tushare/SKILL.md      # 数据探索入口（自然语言 → 行情/财务/宏观）
│   ├── data-pipeline/SKILL.md
│   ├── factor-research/SKILL.md
│   ├── backtest/SKILL.md
│   ├── trade-sheet/SKILL.md
│   └── quarterly-review/SKILL.md
├── config.yaml             # 用户配置（标的池、参数、数据源）
├── data/                   # 数据文件（gitignore）
├── reports/                # 回测报告
└── tests/                  # 测试
```
