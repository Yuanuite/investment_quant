---
name: tushare
description: Tushare 金融数据探索——自然语言驱动行情/财务/估值/资金流/板块/宏观研究，输出摘要或导出为回测就绪格式。触发词：看走势、查财报、估值分析、资金流追踪、板块轮动、拉数据、导出CSV。
allowed-tools: Read, Write, Edit, Bash, Glob, Grep
---

# Tushare — 金融数据探索

自然语言驱动的 A 股数据研究。把"看看这只股票""查财报趋势""哪个板块最强"这类请求转成可执行的数据工作流。

---

## Framework Integration（本框架内的定位）

本 Skill 是 Investment Quant SOP 6 个 Skill 中的**探索入口**：

```
tushare ──→ data-pipeline ──→ factor-research ──→ backtest ──→ trade-sheet ──→ quarterly-review
 (探索)      (批量入库)         (因子验证)          (回测)       (交易)         (复盘)
```

### 与其他 Skill 的关系

| 用户意图 | 用哪个 Skill | 下游可路由到 |
|---------|-------------|------------|
| "看看这只股票最近怎么样" | **tushare**（本 Skill） | — |
| "筛一批高 ROE 低 PE 的票" | **tushare** | → `/factor-research` 验证筛选逻辑 |
| "把这个标的的行情导出做回测" | **tushare** | → 写入 `data/raw/`，对齐 Bar schema |
| "每月定时拉取全量数据" | `/data-pipeline` | — |
| "验证 ROE 因子是否有效" | `/factor-research` | → `/backtest` |
| "跑完整回测验证策略" | `/backtest` | → `/trade-sheet` |

### 向下游 Skill 传递数据的约定

当用户说"导出这个数据做回测"时，**必须**调用本框架的 `src/data_fetcher.py` 写入 `data/raw/`，格式对齐 `Bar` dataclass。这样后续管线（02_clean → 03_features → ...）可直接消费。

```python
# 桥接示例：从 tushare 探索结果写入回测管线
from src.data_fetcher import TushareFetcher
from sop.schemas import Bar, write_jsonl

fetcher = TushareFetcher(token=cfg.tushare_token)
# ...获取数据后...
bars = [Bar(symbol=..., timestamp=..., open=..., ...) for ...]
write_jsonl(f"data/raw/{code.replace('.', '_')}.jsonl", bars)
```

---

## What this skill is for

- 看某只股票、指数、ETF 最近走势
- 查公司基本资料、估值、财务趋势
- 做多标的横向对比
- 看资金流、北向资金、龙虎榜、板块强弱
- 梳理公告、新闻、研报、政策线索
- 查看 CPI / PPI / PMI / 社融 / 利率等宏观数据
- 导出 CSV / parquet 供后续分析或回测使用
- 生成简洁研究摘要，而不是只吐原始字段表

## What this skill is NOT for

- 直接给买卖建议或替代投资顾问
- 自动下单或执行交易
- 复杂回测引擎、组合优化系统的实现（用 `/backtest` Skill）
- 在没有 Tushare 权限/积分支持的情况下强行伪造数据

---

## Environment check

在请求数据前做前置校验：

1. 检查 Python 3.7+ 可用
2. 检查 `tushare` 包是否已安装
3. **从 `config.yaml` 读取 `data.tushare_token`**（优先），降级为 `TUSHARE_TOKEN` 环境变量
4. 必要时做轻量冒烟测试（如 `trade_cal` 接口）
5. 如用户请求高权限接口，提前提示积分/权限限制

```python
# Token 读取优先级
import os
from pathlib import Path
import sys; sys.path.insert(0, str(Path.cwd()))
from sop.config import Config
cfg = Config.from_yaml()
token = cfg.tushare_token or os.getenv("TUSHARE_TOKEN", "")
```

若缺失 token，提示：
- 在 `config.yaml` 的 `data.tushare_token` 字段填入你的 token
- 或 `export TUSHARE_TOKEN=your_token`

---

## Intent taxonomy

先识别任务类型，再决定接口组合。

### 1. 行情 / 趋势
常用接口：`daily`, `pro_bar`, `weekly`, `monthly`, `daily_basic`

### 2. 基本资料 / 标的识别
常用接口：`stock_basic`, `fund_basic`, `index_basic`, `stock_company`

### 3. 财务 / 公司质量
常用接口：`income`（营收/净利润趋势优先）, `fina_indicator`（ROE/毛利率）, `balancesheet`, `cashflow`

### 4. 估值 / 基本面指标
常用接口：`daily_basic`, `fina_indicator`

### 5. 资金流 / 市场行为
常用接口：`moneyflow`, `moneyflow_hsgt`, `hsgt_top10`, `top_list`

### 6. 板块 / 指数 / 主题
常用接口：`index_basic`, `index_daily`, `index_classify`, `sw_daily`, `ths_index`, `dc_index`

### 7. 打板 / 情绪
常用接口：`limit_list_d`, `limit_step`, `dc_hot`

### 8. 公告 / 新闻 / 研报
常用接口：`anns_d`, `news`, `major_news`, `research_report`

### 9. 宏观 / 跨市场
常用接口：`cn_cpi`, `cn_ppi`, `cn_pmi`, `cn_gdp`, `cn_m`, `shibor`, `us_tycr`

### 10. 导出 / 研究准备
取决于上游任务。核心规则：如目标是回测，必须写入 `data/raw/` 并对齐 `Bar` schema。

全部接口详见 `references/数据接口.md`。

---

## Entity resolution rules

- 证券代码统一为 Tushare 标准格式：`600519.SH`、`000001.SZ`
- 默认按 A 股理解，除非用户明确提到港股/美股/基金
- 裸代码如 `000001` 补全规则：6 位数字 → 深市 `000001.SZ`，需确认

### 时间默认值

- "最近走势" → 默认近 20 个交易日
- "这段时间" → 默认近 3 个月
- "财报/业绩" → 默认最近 8 个季度 + 最近年度
- "资金流最近如何" → 默认近 5~20 个交易日

---

## Data retrieval rules

- **文档先行**：先确认接口名、必填参数、字段、积分限制
- **分段拉取**：日线按季度切片，财报按年份切片，多标的按标的分批
- **重试与限流**：仅对网络抖动/超时做有限重试，参数错误不盲重试
- **分段合并**：合并 → 去重 → 排序 → 记录失败分段

---

## Output contract

优先按此结构输出：

1. **一句话结论**
2. **数据范围与口径**
3. **关键指标 / 关键表格**
4. **异常点 / 风险点 / 解释限制**
5. **如有本地输出，给出文件路径**

---

## Downstream routing（探索结束后的下一步）

每次探索任务完成后，根据用户意图主动建议下一步：

| 用户说了什么 | 建议路由 |
|------------|---------|
| "这个因子看起来有用" | → 用 `/factor-research <假设描述>` 做因子假设验证 |
| "把这批数据接入回测" | → 调用 `src/data_fetcher.py` 写入 `data/raw/`，然后 `python scripts/02_clean.py` |
| "我想定期拉这个数据" | → 用 `/data-pipeline` 配置月度自动管线 |
| "这个策略想跑回测" | → 用 `/backtest` 运行完整 8 步管线 |
| "下个月按这个调仓" | → 用 `/trade-sheet` 生成月度交易表 |

---

## Workflow templates

### 1. 单标的行情分析
1. 解析标的 → 2. 确定时间范围 → 3. 取行情 + 基础指标 → 4. 输出结论 + 关键数字

### 2. 多标的横向对比
1. 锁定对象 → 2. 统一时间口径 → 3. 选 3~5 个关键指标 → 4. 输出对比表 + 总结

### 3. 财务质量快照
1. 拉最近 8 季度 + 年度核心数据 → 2. 区分营收/利润/毛利率/ROE/现金流 → 3. 标出改善/恶化点

### 4. 综合研究简报
1. 一句话结论 → 2. 行情 → 3. 财务趋势 → 4. 估值水平 → 5. 资金流 → 6. 催化 → 7. 风险点 → 8. 值得深挖的问题

---

## Best practices

- 先理解任务，再选接口
- 先给结论，再给证据
- 默认说人话，不堆字段名
- 大任务先给执行计划，再开跑
- 导出任务保留脚本、元信息、文件路径
- **探索结束后，指引用户进入框架的下一步 Skill**

---

## Reference

- 全部数据接口：`references/数据接口.md`
- 示例脚本：`scripts/stock_data_demo.py`, `scripts/fund_data_demo.py`
- 框架配置文件：`config.yaml`（token 放在 `data.tushare_token` 字段）
