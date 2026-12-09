# League of Legends Match Dynamics & System Balance Analytics

[Live Interactive BI Dashboard](https://lol-match-dynamics-analytics-hdczfd56uayzenzx8btddl.streamlit.app/) · [中文主页](README.md) · [English Analysis Report](reports/analysis_report.en.md) · [中文深度分析报告](reports/analysis_report.md) · [Executed Walkthrough Notebook](notebooks/lol_match_dynamics_walkthrough.ipynb) · [Interactive Champion Explorer](https://ryshcyn.github.io/lol-match-dynamics-analytics/reports/figures_en/09_champion_archetypes_interactive.html)

**Macro snowball dynamics, objective-to-gold equivalence, elemental drake balance, and real-time win-probability attribution across 2.11 million ranked 5-minute timeline snapshots.**

`Python` · `DuckDB / SQL` · `LightGBM` · `SHAP` · `SciPy` · `Streamlit` · `Plotly`

---

## Key Research Questions

1. **Snowball Elasticity**: How much marginal win probability does a +1,000 team gold lead generate at 5, 10, 15, 20, and 25 minutes, and how does lead conversion differ across rank tiers?
2. **Objective-to-Gold Equivalence**: Controlling for team gold differential, what is the exact gold-equivalent value of +1 Elemental Drake, +1 Tower, +1 Void Grub, +1 Rift Herald, and +1,000 Team XP?
3. **System & Role Balance**: Do the six elemental drakes exhibit measurable win-rate disparities? How does individual lane carry leverage differ across Top, Jungle, Mid, Bot, and Support?
4. **Real-Time Win Modeling & Attribution**: How accurately can match outcomes be predicted at each 5-minute milestone, and which features drive 15-minute win probability?

---

## Key Findings

Analyzed **39,954 Solo/Duo Ranked matches (`queue_id = 420`)**, **399,540 participant records**, and **2,108,090 five-minute timeline snapshots** (Feb 2024 – Jan 2026, 85 patches; **88.86% Diamond+**, **100.00%** foreign-key join coverage):

- **Diminishing Snowball Elasticity**: Marginal win-rate lift per **+1,000 team gold** decays from **+15.84 pp at 5 min** to **+9.75 pp at 15 min** and **+8.80 pp at 25 min**.
- **Objective Gold Equivalence (15m / 20m)**: Controlling for team gold diff, **+1 Elemental Drake ≈ +1,028.6 G / +1,119.5 G**, **+1,000 Team XP ≈ +375.8 G / +468.5 G**, and **+1 Tower map-control premium ≈ +190.8 G**.
- **Elemental Drake Balance (20m)**: **Ocean (67.29%)** and **Hextech (67.29%)** lead, while **Chemtech (65.54%)** trails by **1.75 pp**.
- **Role Carry Leverage (15m)**: Across the four income roles, marginal win-rate lift per +1k individual gold lead ranks **Jungle (+13.31 pp) > Mid (+12.33 pp) > Bot (+11.15 pp) >> Top (+7.62 pp)**.
- **Real-Time Win Prediction (`match_id`-grouped split)**: LightGBM ROC-AUC rises from **0.6779 (5m)** to **0.8385 (15m)** and **0.9102 (25m)** (Brier Score **0.1212**); top 15m SHAP drivers are **Team Gold Diff (37.04%)**, **Team XP Diff (17.22%)**, and **Dragon Diff (13.96%)**.

![Figure 1: Ranked Match Snowball Win-Rate Matrix](reports/figures_en/01_snowball_heatmap.png)

![Figure 4: Objective Gold Equivalence](reports/figures_en/04_objective_gold_equivalence.png)

---

## Repository Structure

```text
sql/          DuckDB 5-table star warehouse schema and 4 analytical SQL scripts
src/          ETL, system balance & gold-equivalence analytics, LightGBM/SHAP, bilingual plotting
app/          3-tab interactive Streamlit + Plotly BI dashboard
notebooks/    Executed exploratory walkthrough notebook
reports/      Bilingual reports (ZH/EN), metrics_summary.json, and ZH/EN figures
tests/        Unit tests for warehouse integrity, statistical invariants, and artifact completeness
data/raw/     Raw CSV input directory (.gitignore excluded)
```

---

## Quick Reproduction

Python 3.11+ recommended:

```bash
pip install -r requirements.txt
```

1. Download [LoL Match Intervals: 2 Million In-Game Snapshots (2026)](https://www.kaggle.com/datasets/nathansmallcalder/league-of-legends-match-interval-snapshots-2026) from Kaggle and place the 5 CSV files in `data/raw/`.
2. Run the full warehouse, SQL, modeling, and bilingual figure pipeline:
   ```bash
   python -m src.pipeline
   ```
3. Run unit tests:
   ```bash
   python -m unittest discover -s tests -v
   ```
4. Launch the interactive BI dashboard locally (or open the [Live Hosted Dashboard](https://lol-match-dynamics-analytics-hdczfd56uayzenzx8btddl.streamlit.app/)):
   ```bash
   streamlit run app/dashboard.py
   ```
