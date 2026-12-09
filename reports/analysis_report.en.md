# League of Legends Ranked Match Dynamics & System Balance Analysis

**Dataset Scope**: 39,954 Solo/Duo Ranked matches · 2,108,090 five-minute timeline snapshots (2024-02-21 to 2026-01-30, spanning 85 patches)  
**Objective**: Quantify economic snowball elasticity, objective-to-gold equivalence, elemental drake balance, five-role carry leverage, and real-time win-probability attribution across high-ELO ranked play.

---

## 1. Executive Summary

1. **High-ELO Sample Composition & Side-Balance Divergence**: Among 39,954 ranked matches, **88.86%** occur in Diamond or above (with **62.46%** in Apex tiers: Master, Grandmaster, and Challenger). While aggregate Blue-side win rate is nearly neutral (**49.81%**), rank stratification exposes a structural split: **Apex matches favor Blue side at 51.71%**, whereas Diamond (46.37%) and Emerald & Below (47.47%) tilt toward Red side—indicating that high-ELO draft priority and map geometry outweigh standard Red-side MMR compensation.
2. **Diminishing Snowball Elasticity Over Match Time**: At 5 minutes, each **+1,000 team gold lead** at an even game state raises win probability by **+15.84 percentage points** (+2,000 gold already yields a **77.91%** predicted win rate). By 15 minutes this marginal lift decays to **+9.75 pp**, stabilizing at **+8.80 pp** by 25 minutes as aggregate team gold inflates and bounty mechanics take effect.
3. **Objective-to-Gold Equivalence**: Controlling for team gold differential at 15 minutes via multivariable logistic regression, **+1 Elemental Drake equals +1,028.6 team gold** (rising to **+1,119.5 gold** at 20 minutes; Odds Ratio = 1.30–1.34), **+1,000 team XP equals +375.8 gold** (**+468.5 gold** at 20 minutes), and **+1 Tower adds +190.8 gold** in pure map-control and vision premium beyond the turret bounty already captured in team gold.
4. **Elemental Drake Power Gradient**: At 20 minutes, securing at least one **Ocean Drake (67.29%)** or **Hextech Drake (67.29%)** yields the highest win rate, whereas **Chemtech Drake (65.54%)** trails by **1.75 percentage points** (95% CI half-width ±0.75 pp), pointing to a measurable tuning gap in base drake buff utility.
5. **Five-Role Carry Sensitivity & the "Top Lane Island" Effect**: Across the four primary income roles at 15 minutes, marginal win-rate lift per +1,000 individual lane gold lead ranks **Jungle (+13.31 pp) > Mid (+12.33 pp) > Bot (+11.15 pp) >> Top (+7.62 pp)**—Top lane delivers only **57%** of Jungle's win-rate leverage. Support displays an apparent **+20.82 pp** slope, which reflects strong confounding: a +1k support gold lead is a proxy for decisive 2v2 bot-lane dominance, turret plates, and early dragon control rather than direct item-scaling output.
6. **Real-Time Win Prediction & SHAP Attribution**: Under a strict `match_id`-grouped 80/20 split, LightGBM ROC-AUC rises monotonically from **0.6779 (5m)** to **0.8385 (15m)** and **0.9102 (25m)**, while Brier Score improves to **0.1212**. At 15 minutes, **Team Gold Diff (37.04%)**, **Team XP Diff (17.22%)**, and **Dragon Diff (13.96%)** account for **68.22%** of global `|SHAP|` attribution, and combined **Bot + Support lane gold diffs (11.51%)** outweigh Mid (3.06%) and Top (1.85%) combined.

---

## 2. Data Architecture & Quality Audit

Five raw CSV tables are ingested into a relational DuckDB star warehouse (`sql/01_build_warehouse.sql`) and audited prior to modeling:

| Table | Role | Rows | Quality Audit Summary |
| :--- | :--- | ---: | :--- |
| `dim_match` | Match Dimension | 39,954 | 100% `CLASSIC` Solo/Duo Ranked (`queue_id = 420`); mean duration **27.85 min** |
| `dim_participant` | Player-Match Dimension | 399,540 | Only 66 `UNKNOWN` position rows (**0.0165%**), excluded from role-level queries |
| `fact_interval` | 5-Min Telemetry Fact | 2,108,090 | **100.00%** foreign-key join coverage against `dim_participant` on `(participant_pk, match_id)` |
| `dim_champion` / `dim_item` | Lookup Dimensions | 173 / 635 | Used for champion archetype clustering and 15-min item spike profiling |

> **Anti-Duplication & Anti-Leakage Controls**:
> - Team-level metrics and regressions query a deduplicated view (`v_team_interval`) restricted to **Blue Team (`team_id = 100`)** so each match is counted exactly once without symmetric standard-error inflation.
> - Train/test evaluation splits **80/20 by `match_id`** (stratified on outcome), guaranteeing zero cross-timestamp leakage of the same match.

---

## 3. Macro Pacing, Snowball Matrix & Rank Conversion

### 3.1 Rank Composition & Side Balance

| Rank Tier | Matches | Share | Mean Duration (min) | Median Duration (min) | Blue Win Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Apex (Master+)** | 24,954 | 62.46% | 27.55 | 27.78 | **51.71%** |
| **Diamond** | 10,546 | 26.40% | 28.18 | 28.37 | 46.37% |
| **Emerald & Below** | 3,474 | 8.69% | 28.91 | 29.25 | 47.47% |
| Unranked | 980 | 2.45% | 28.47 | 28.66 | 46.73% |

Apex matches conclude **1.36 minutes faster** on average than Emerald & Below while exhibiting a distinct Blue-side advantage (51.71%).

### 3.2 Snowball Win-Rate Matrix & Marginal Elasticity Decay

![Figure 1: Ranked Match Snowball Win-Rate Matrix](figures_en/01_snowball_heatmap.png)

![Figure 2: Diminishing Snowball Elasticity Over Match Time](figures_en/02_snowball_elasticity.png)

| Timestamp | Matches | Log-Odds / +1k Gold | Marginal Win-Rate Lift (+1k Gold) | Predicted WR (+2k Gold) | Predicted WR (+4k Gold) |
| :---: | ---: | :---: | :---: | :---: | :---: |
| 5 min | 39,512 | 0.6338 | **+15.84 pp** | 77.91% | 92.61% |
| 10 min | 39,385 | 0.5360 | **+13.40 pp** | 74.13% | 89.33% |
| 15 min | 39,265 | 0.3902 | **+9.75 pp** | 67.99% | 82.25% |
| 20 min | 36,216 | 0.3581 | **+8.95 pp** | 66.38% | 80.16% |
| 25 min | 30,349 | 0.3524 | **+8.80 pp** | 65.68% | 79.48% |

### 3.3 High-ELO vs. Lower-ELO Lead Conversion

![Figure 3: Mid-Game Lead Conversion and Closeout Speed by Rank Tier](figures_en/03_rank_lead_conversion.png)

When leading by at least +2,000 gold at 15 minutes, **Apex (Master+) teams convert at 84.02%** (15,398 samples) versus **82.56%** in **Emerald & Below** (2,007 samples; +1.46 pp, $\chi^2 = 2.70, p = 0.1004$) while closing games out more quickly.

---

## 4. Objective Gold Equivalence, Elemental Drakes & Role Leverage

### 4.1 Objective-to-Gold Equivalence

![Figure 4: Objective Gold Equivalence at 15 Min and 20 Min](figures_en/04_objective_gold_equivalence.png)

Controlling for `team_gold_diff`, the marginal win-probability contribution of each non-gold objective expressed in equivalent team gold is:

| Objective / Metric | 15m Gold Equivalent | 15m Odds Ratio | 20m Gold Equivalent | 20m Odds Ratio |
| :--- | ---: | :---: | ---: | :---: |
| **Elemental Drake (+1 Drake)** | **+1,028.6 G** | 1.3390 | **+1,119.5 G** | 1.3018 |
| **Team XP Diff (+1,000 XP)** | **+375.8 G** | 1.1126 | **+468.5 G** | 1.1167 |
| **Tower (+1 Tower)** | +190.8 G | 1.0556 | +105.9 G | 1.0253 |
| **Rift Herald (+1 Herald)** | +1.3 G | 1.0004 | +170.2 G | 1.0409 |
| **Void Grub (+1 Grub)** | +68.8 G | 1.0197 | +16.7 G | 1.0039 |

> **Patch Context Note**: Under the 2025–2026 seasonal map schedule (Season 15/16), Baron Nashor spawns at 25:00, so `team_baron_diff` is identically zero at the 20-minute snapshot. Because turret gold bounties are already included in `team_gold_diff`, the **+190.8 G** tower coefficient isolates pure **map-pressure and vision-line value**.

### 4.2 Elemental Drake Balance Audit

![Figure 5: Elemental Drake Win-Rate Balance](figures_en/05_elemental_dragons.png)

Across 15,300+ team observations per elemental type at 20 minutes, **Ocean (67.29% ± 0.74%)** and **Hextech (67.29% ± 0.74%)** lead the field, while **Chemtech (65.54% ± 0.75%)** lags by **1.75 pp**, indicating weaker general-purpose combat value in fast-paced high-ELO games.

### 4.3 Five-Role Carry Sensitivity & Confounding Diagnosis

![Figure 6: Role Carry Sensitivity to Individual Gold Leads](figures_en/06_role_carry_sensitivity.png)

- **Core Income Roles (15m)**: **Jungle (+13.31 pp / +1k) > Mid (+12.33 pp) > Bot (+11.15 pp) >> Top (+7.62 pp)**. Jungle retains the highest leverage across all evaluated timestamps (10m/15m/20m), whereas Top lane's geographic isolation limits +1k-ahead win rate to 64.72% (versus 71.82% for Jungle).
- **Support Economy Signal (+20.82 pp / +1k)**: Because supports earn minimal passive gold, reaching a +1,000 gold lead at 15 minutes almost exclusively occurs when the bot duo dominates lane, collects plates, and wins early skirmishes—making support gold a **high-leverage proxy for team-wide bot-side snowballing** rather than a causal prescription to funnel gold to supports.

---

## 5. Real-Time Win Prediction, SHAP Attribution & Meta Archetypes

### 5.1 Multi-Timestamp LightGBM Performance & SHAP Attribution

![Figure 7: LightGBM Real-Time Win Prediction and 15-Min SHAP Attribution](figures_en/07_model_and_shap.png)

| Timestamp | Test Matches | ROC-AUC | Accuracy | LogLoss | Brier Score |
| :---: | ---: | :---: | :---: | :---: | :---: |
| 5 min | 7,903 | 0.6779 | 62.82% | 0.6416 | 0.2254 |
| 10 min | 7,874 | 0.7727 | 70.37% | 0.5711 | 0.1942 |
| **15 min** | **7,847** | **0.8385** | **75.72%** | **0.4938** | **0.1641** |
| 20 min | 7,218 | 0.8740 | 78.80% | 0.4420 | 0.1446 |
| 25 min | 6,023 | 0.9102 | 82.73% | 0.3784 | 0.1212 |

At 15 minutes, **Team Gold Diff (37.04%)**, **Team XP Diff (17.22%)**, and **Dragon Diff (13.96%)** lead global `|SHAP|` importance. Among individual lane differentials, **Bot (6.63%) + Support (4.88%) = 11.51%** strongly outranks Mid (3.06%) and Top (1.85%), reinforcing the bot-side/dragon strategic axis.

### 5.2 Champion Archetype Clustering & 15-Min Item Spikes

![Figure 8: Champion Early-Game Power vs. Overall Win Rate](figures_en/08_champion_archetypes.png)

- K-Means clustering across 167 champions (≥500 games, Silhouette = 0.2191) partitions the roster into four actionable archetypes: **Early Snowballers (37)**, **Late Scalers (32)**, **Lane-Only Bullies (51)**, and **Underperforming / High-Skill (47)** (interactive explorer: [09_champion_archetypes_interactive.html](https://ryshcyn.github.io/lol-match-dynamics-analytics/reports/figures_en/09_champion_archetypes_interactive.html)).
- Top 15-minute completed item win rates are **Mejai's Soulstealer (78.98%)**, **Infinity Edge (71.03%)**, and **Navori Flickerblade (69.81%)**. **Selection-Bias Caveat**: Completing an expensive 3,400g item or purchasing Mejai's before 15 minutes primarily selects for already-snowballing games ("win-more" bias) and must not be interpreted as direct causal item strength.

---

## 6. System Balance & Product Recommendations

1. **Objective Value Rebalancing**:
   - **Buff Chemtech Drake Base Utility**: Given its 1.75 pp win-rate deficit relative to Ocean and Hextech Drakes at 20 minutes, modest base stat tuning can reduce RNG terrain-roll variance.
   - **Strengthen Top-Side Early Map Leverage**: With Void Grubs valued at +68.8 G each at 15 minutes and Top lane carry leverage (+7.62 pp) trailing Jungle/Mid/Bot (+11–13 pp), enhancing cross-map payoffs for top-side objectives (or flattening early dragon stacking) can diversify macro win conditions beyond bot-side skirmishing.
2. **Apex Side-Balance Calibration**:
   - Although aggregate side balance sits near parity (49.81%), Blue side wins **51.71%** in Master+ lobbies. Increasing Red-side MMR compensation specifically in Apex matchmaking pools—or refining river/pit vision symmetry—can mitigate top-tier side bias.
3. **In-Game Win-Probability & Post-Match Review Integration**:
   - Achieving **0.8385 ROC-AUC / 0.1641 Brier Score** by 15 minutes supports live broadcast win-probability overlays and automated post-game **Win Probability Added (WPA)** turning-point diagnostics.

---

## 7. Limitations & Methodological Boundaries

- All telemetry snapshots are observational; logistic regression coefficients and SHAP values capture conditional associations and predictive attribution rather than causal effects from controlled patch A/B experiments.
- Because 88.86% of matches come from Diamond+ EUW solo queue, extrapolating exact snowball slopes to lower ranks should account for higher mechanical variance and longer average match durations.
