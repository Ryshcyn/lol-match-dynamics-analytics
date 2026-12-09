# League of Legends Match Dynamics & Numerical Balance Analytics

[在线交互式 BI 看板](https://lol-match-dynamics-analytics-hdczfd56uayzenzx8btddl.streamlit.app/) · [English Overview](README.en.md) · [中文深度分析报告](reports/analysis_report.md) · [English Analysis Report](reports/analysis_report.en.md) · [已执行分析 Notebook](notebooks/lol_match_dynamics_walkthrough.ipynb) · [交互式英雄象限图](https://ryshcyn.github.io/lol-match-dynamics-analytics/reports/figures/09_champion_archetypes_interactive.html)

**基于 211 万条排位 5 分钟时间轴快照的宏观滚雪球、地图资源等价经济与实时胜率归因分析。**

`Python` · `DuckDB / SQL` · `LightGBM` · `SHAP` · `SciPy` · `Streamlit` · `Plotly`

---

## 项目回答什么

1. **滚雪球弹性**：不同时间节点（5 / 10 / 15 / 20 / 25 分钟）每领先 +1,000 经济带来多少边际胜率提升？高分段与中低分段的优势转化是否存在差异？
2. **地图资源等价经济**：在控制团队经济差后，1 条元素亚龙、1 座防御塔、1 只虚空巢虫、1 只峡谷先锋与 +1,000 团队经验分别等价于多少团队经济？
3. **数值与生态平衡**：六大元素亚龙是否存在强度梯度？五条分路（TOP / JUNGLE / MIDDLE / BOTTOM / UTILITY）的经济 Carry 权重差异有多大？
4. **实时胜率建模与归因**：前 15 分钟对局状态能以多高准确度预测终局胜负？哪些维度贡献了最大预测权重？

---

## 核心发现

基于 **39,954 场单双排（`queue_id = 420`）**、**399,540 条玩家记录** 与 **2,108,090 条 5 分钟时间轴快照**（2024-02 至 2026-01，覆盖 85 个版本，**88.86% 为钻石及以上高分段**，外键关联覆盖率 **100%**）：

- **滚雪球边际递减**：均势下每领先 **+1,000 经济** 的边际胜率增益从 **5 分钟的 +15.84 pp** 衰减至 **15 分钟的 +9.75 pp** 与 **25 分钟的 +8.80 pp**。
- **地图资源等价经济（15 分钟）**：控制经济差后，**+1 元素亚龙 ≈ +1,028.6 Gold**（20 分钟达 **+1,119.5 Gold**），**+1,000 团队经验 ≈ +375.8 Gold**，**+1 防御塔战略溢价 ≈ +190.8 Gold**。
- **元素龙数值梯度（20 分钟）**：海洋亚龙（**67.29%**）与海克斯亚龙（**67.29%**）并列最高，炼金亚龙（**65.54%**）显著低 **1.75 pp**。
- **五路 Carry 权重（15 分钟）**：四吃钱位按单人 +1k 经济边际胜率排序为 **打野（+13.31 pp）> 中单（+12.33 pp）> 下路（+11.15 pp）>> 上单（+7.62 pp）**。
- **实时胜率预测（按 `match_id` 防泄漏切分）**：LightGBM ROC-AUC 从 5 分钟 **0.6779** 攀升至 15 分钟 **0.8385** 与 25 分钟 **0.9102**（Brier Score **0.1212**）；15 分钟 SHAP 前三为 **团队经济差（37.04%）、团队经验差（17.22%）、小龙数差（13.96%）**。

![滚雪球胜率矩阵](reports/figures/01_snowball_heatmap.png)

![地图资源等价经济价值](reports/figures/04_objective_gold_equivalence.png)

---

## 目录结构

```text
sql/          DuckDB 5 表星型数仓建表与 4 个标准 SQL 指标分析脚本
src/          数据入库、数值平衡与等价经济分析、LightGBM/SHAP 建模及图表导出
app/          Streamlit + Plotly 三页交互式 BI 监控看板
notebooks/    已完整执行的探索性分析 Walkthrough Notebook
reports/      中英文深度分析报告、可复现指标 JSON 及中/英文双语图表（figures/ & figures_en/）
tests/        数据完整性、统计单调性与模型输出边界单元测试
data/raw/     原始 CSV 输入目录（.gitignore 忽略，不随仓库分发）
```

---

## 快速复现

建议使用 Python 3.11+ 环境：

```bash
pip install -r requirements.txt
```

1. **获取数据**：从 Kaggle 下载 [LoL Match Intervals: 2 Million In-Game Snapshots (2026)](https://www.kaggle.com/datasets/nathansmallcalder/league-of-legends-match-interval-snapshots-2026)，将 5 个 CSV 放入 `data/raw/`。
2. **运行全量分析与建模管线**（构建 DuckDB 数仓、执行 SQL、训练 5 时间节点 LightGBM + SHAP、导出 9 张图表与汇总指标）：
   ```bash
   python -m src.pipeline
   ```
3. **运行单元测试**：
   ```bash
   python -m unittest discover -s tests -v
   ```
4. **启动交互式 BI 看板**（或直接访问 [在线部署版](https://lol-match-dynamics-analytics-hdczfd56uayzenzx8btddl.streamlit.app/)）：
   ```bash
   streamlit run app/dashboard.py
   ```

---

## 数据来源与限制

- 原始数据来源：[Kaggle - League of Legends Match Interval Snapshots (2026)](https://www.kaggle.com/datasets/nathansmallcalder/league-of-legends-match-interval-snapshots-2026)。
- 原始大数据文件与本地 `.duckdb` 不随仓库分发；`reports/` 下已保存完整分析报告、图表与精确汇总 JSON，可直接在线阅读。
- 所有回归与 SHAP 归因反映观察性数据下的条件关联，不直接等同于受控 A/B 实验因果推断。
