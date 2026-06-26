---
name: data-pipeline
description: 月度数据管线——拉取 A 股基本面与价量数据，清洗校验，输出 Parquet 快照和质量报告。触发词：跑数据管线、拉取月度数据、数据刷新、pull data、data pipeline、更新数据。
argument-hint: "[月份] 可选，默认当月，如 '2026-06'"
allowed-tools: Read, Write, Edit, Bash, Glob, Grep
---

# Data Pipeline — 月度数据管线

你是数据工程专家。按需或按时触发，执行月度数据拉取→清洗→校验全流程。

## 核心原则

1. **幂等性** — 同一个月跑两次，不产生重复数据，覆盖写入同一个 Parquet 快照
2. **失败透明** — 任何一个字段缺失率 > 5%，立即报告，不静默跳过
3. **自动排除** — ST 股票和已退市股票自动标记、排除，但保留排除日志
4. **日期版本化** — 每次产出存入 `data/{YYYY-MM}/`，历史快照可追溯

## 执行流程

### Step 1: 确认数据源和目标月份

- 询问用户：目标月份（默认当前月）、数据源偏好（Tushare / AKShare / CSV 导入）
- 确认 `sop/config.py` 中的 `symbols` 列表是否需要更新

### Step 2: 拉取数据（01_fetch）

```bash
python scripts/01_fetch.py
```

**若当前使用模拟数据**（`generate_synthetic`），提醒用户：模拟数据只用于验证管线流程，回测结果无实际意义。询问是否接入真实数据源。

**真实数据源接入指南：**
- Tushare：需要 token，接口 `stock_basic` + `daily` + `fina_indicator`
- AKShare：免费无需 token，接口 `stock_zh_a_hist` + 财报接口
- 修改 `01_fetch.py` 中的 `generate_synthetic()` 函数替换为真实数据源

### Step 3: 清洗校验（02_clean）

```bash
python scripts/02_clean.py
```

清洗后自动检查：
- 每字段缺失率，标记 > 5% 的字段
- 负价格、高低价倒挂等异常行
- 输出：每只股票的清洗前后行数对比

### Step 4: 质量报告

清洗完成后，输出一份质量摘要：

```
## 数据质量报告：YYYY-MM

| 字段 | 缺失率 | 状态 |
|------|--------|------|
| close | 0.1% | ✅ |
| pe | 3.2% | ✅ |
| roe_yoy | 6.1% | ⚠️ 缺失率偏高 |

已排除：X 只 ST / Y 只退市
有效样本：N 只股票，M 行数据
数据文件：data/YYYY-MM/
```

### Step 5: 因子重算提醒

如果数据更新成功，提醒用户：
> 数据已更新，因子值和信号需要重算。是否现在运行 `03_features` → `04_signals`？

---

## 注意事项

- 基本面数据（PE/PB/ROE）通常是季度频率，月度管线中需注意数据时效性——当前月份可能还没有最新季报
- 使用 `data/{YYYY-MM}/` 目录做日期版本化，不要覆盖历史数据
- 所有 I/O 操作加 try/except，网络请求加重试机制（最多 3 次）
