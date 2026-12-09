"""Publication-grade bilingual (ZH / EN) static PNG and interactive HTML chart generators."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from src.config import DRAGON_LABELS_EN, FIGURES_DIR, PALETTE, ROLE_LABELS_EN, ROLE_LABELS_ZH

Language = Literal["zh", "en"]

# Configure crisp CJK + Latin font rendering on macOS / Linux / Windows
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OBJECTIVE_LABELS_EN: Dict[str, str] = {
    "team_xp_diff_k": "Team XP Diff (+1,000 XP)",
    "team_tower_diff": "Tower (+1 Tower)",
    "team_dragon_diff": "Elemental Drake (+1 Drake)",
    "team_void_grub_diff": "Void Grub (+1 Grub)",
    "team_herald_diff": "Rift Herald (+1 Herald)",
    "team_baron_diff": "Baron Nashor (+1 Baron)",
}

FEATURE_LABELS_EN: Dict[str, str] = {
    "team_gold_diff": "Team Gold Diff",
    "team_xp_diff": "Team XP Diff",
    "team_cs_diff": "Team CS Diff",
    "team_kill_diff": "Team Kill Diff",
    "team_tower_diff": "Tower Diff",
    "team_inhibitor_diff": "Inhibitor Diff",
    "team_dragon_diff": "Dragon Diff",
    "team_void_grub_diff": "Void Grub Diff",
    "team_herald_diff": "Rift Herald Diff",
    "team_baron_diff": "Baron Diff",
    "top_gold_diff": "Top Lane Gold Diff",
    "jg_gold_diff": "Jungle Gold Diff",
    "mid_gold_diff": "Mid Lane Gold Diff",
    "bot_gold_diff": "Bot Lane Gold Diff",
    "sup_gold_diff": "Support Gold Diff",
}

ARCHETYPE_LABELS_EN: Dict[str, str] = {
    "前期强势版本之子 (Early Snowballers)": "Early Snowballers",
    "中后期发力大核 (Late Scalers)": "Late Scalers",
    "对线强势难终结 (Lane-Only Bullies)": "Lane-Only Bullies",
    "弱势/高难度英雄 (Underperforming)": "Underperforming / High-Skill",
}


def _apply_clean_style(ax: plt.Axes, title: str, subtitle: str = "") -> None:
    """Apply consistent editorial styling to a Matplotlib Axes object.

    Args:
        ax: Target Matplotlib axes.
        title: Main chart title.
        subtitle: Optional smaller explanatory subtitle.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    if subtitle:
        ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=12.0, fontweight="bold", color=PALETTE["navy"], pad=12)
    else:
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=PALETTE["navy"], pad=10)


def plot_snowball_heatmap(
    snowball_matrix: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Render the minute x gold-differential snowball win-rate heatmap.

    Args:
        snowball_matrix: DataFrame from ``02_snowball_and_rank.sql`` Q2.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    piv = snowball_matrix.pivot(index="gold_bucket", columns="minute", values="win_rate_pct")
    piv = piv.sort_index(ascending=False)
    piv.index = [idx.split(". ", 1)[1] if ". " in idx else idx for idx in piv.index]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    cbar_label = "蓝色方胜率 (%)" if lang == "zh" else "Blue Team Win Rate (%)"
    sns.heatmap(
        piv,
        annot=True,
        fmt=".1f",
        cmap="RdBu",
        center=50.0,
        vmin=0,
        vmax=100,
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"label": cbar_label},
        ax=ax,
    )
    if lang == "zh":
        ax.set_xlabel("对局时间节点（分钟）", fontsize=11, color=PALETTE["navy"])
        ax.set_ylabel("团队经济差区间（Gold）", fontsize=11, color=PALETTE["navy"])
        title = "图 1：英雄联盟排位对局滚雪球胜率矩阵（时间节点 × 团队经济差）\n高分段样本为主（88.9% 钻石及以上），+3k 经济领先在 15 分钟即锁定超 85% 胜率"
    else:
        ax.set_xlabel("Match Timestamp (Minutes)", fontsize=11, color=PALETTE["navy"])
        ax.set_ylabel("Team Gold Differential Bucket (Gold)", fontsize=11, color=PALETTE["navy"])
        title = "Figure 1: Ranked Match Snowball Win-Rate Matrix (Minute × Team Gold Diff)\nHigh-ELO dominated sample (88.9% Diamond+); a +3k lead at 15 min secures >85% win rate"
    ax.set_title(title, loc="left", fontsize=11.8, fontweight="bold", color=PALETTE["navy"], pad=12)

    path = out_dir / "01_snowball_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_snowball_elasticity(
    elasticity_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Plot marginal win-rate lift per +1k gold and predicted win probabilities over time.

    Args:
        elasticity_df: Output of ``compute_snowball_elasticity``.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(9.2, 5.2))
    x = elasticity_df["minute"]

    bar_lbl = "均势下每 +1,000 经济边际胜率增益 (pp)" if lang == "zh" else "Marginal Win-Rate Lift per +1k Gold at Even State (pp)"
    bars = ax1.bar(x - 0.6, elasticity_df["marginal_win_pp_per_1k_at_even"], width=1.6, color=PALETTE["blue"], alpha=0.85, label=bar_lbl)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.35, f"+{h:.1f}pp", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=PALETTE["blue"])

    ax1.set_xticks(x)
    ax1.set_ylim(0, elasticity_df["marginal_win_pp_per_1k_at_even"].max() * 1.28)
    if lang == "zh":
        ax1.set_xlabel("对局时间（分钟）", fontsize=11)
        ax1.set_ylabel("均势边际胜率增益（百分点 / +1k Gold）", fontsize=10.5, color=PALETTE["blue"])
        _apply_clean_style(
            ax1,
            "图 2：经济滚雪球弹性随时间衰减规律（边际收益 vs 绝对胜率）",
            "前期每 1,000 经济差边际含金量最高；随后期总经济膨胀，相同绝对经济差的边际胜率增益递减",
        )
        l2_lbl, l4_lbl, y2_lbl = "领先 +2,000 经济预测胜率 (%)", "领先 +4,000 经济预测胜率 (%)", "预测胜率 (%)"
    else:
        ax1.set_xlabel("Match Timestamp (Minutes)", fontsize=11)
        ax1.set_ylabel("Marginal Win-Rate Lift (pp per +1k Gold)", fontsize=10.5, color=PALETTE["blue"])
        _apply_clean_style(
            ax1,
            "Figure 2: Diminishing Snowball Elasticity Over Match Time",
            "Early +1,000 gold leads carry the highest marginal impact before total gold inflation dilutes absolute leads",
        )
        l2_lbl, l4_lbl, y2_lbl = "Predicted Win Rate at +2,000 Gold (%)", "Predicted Win Rate at +4,000 Gold (%)", "Predicted Win Rate (%)"

    ax2 = ax1.twinx()
    ax2.plot(x, elasticity_df["win_prob_at_plus_2k_pct"], marker="o", linewidth=2.4, color=PALETTE["gold"], label=l2_lbl)
    ax2.plot(x, elasticity_df["win_prob_at_plus_4k_pct"], marker="s", linewidth=2.4, color=PALETTE["teal"], label=l4_lbl)
    ax2.set_ylabel(y2_lbl, fontsize=10.5, color=PALETTE["navy"])
    ax2.set_ylim(50, 102)
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)

    path = out_dir / "02_snowball_elasticity.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rank_lead_conversion(
    rank_conversion_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Compare 15-minute +2k gold lead conversion rate and closeout speed by rank tier.

    Args:
        rank_conversion_df: Output of ``02_snowball_and_rank.sql`` Q3.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["gold"]][: len(rank_conversion_df)]

    ax = axes[0]
    bars = ax.bar(rank_conversion_df["rank_tier"], rank_conversion_df["lead_conversion_win_rate_pct"], color=colors, width=0.52)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(60, 95)

    ax2 = axes[1]
    bars2 = ax2.bar(rank_conversion_df["rank_tier"], rank_conversion_df["avg_closeout_duration_min"], color=colors, width=0.52)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.1f} min", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set_ylim(20, 32)

    if lang == "zh":
        ax.set_ylabel("15 分钟领先 ≥2k 经济胜率 (%)")
        _apply_clean_style(ax, "图 3A：各分段优势转化率对比", "高分段对中期经济优势的终结稳定性对比")
        ax2.set_ylabel("平均终结时长（分钟）")
        _apply_clean_style(ax2, "图 3B：各分段优势局平均终结时长", "大师及以上分段滚雪球与终结节奏明显更快")
    else:
        ax.set_ylabel("Win Rate When Leading ≥2k Gold at 15m (%)")
        _apply_clean_style(ax, "Figure 3A: Mid-Game Lead Conversion by Rank Tier", "Stability of converting a +2k gold lead at 15 min")
        ax2.set_ylabel("Average Closeout Duration (Minutes)")
        _apply_clean_style(ax2, "Figure 3B: Average Closeout Speed by Rank Tier", "Apex (Master+) teams close out winning states faster")

    path = out_dir / "03_rank_lead_conversion.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_objective_gold_equivalence(
    equiv_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Plot gold-equivalent value of map objectives at 15 min and 20 min.

    Args:
        equiv_df: Output of ``compute_objective_gold_equivalence``.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    for idx, m in enumerate([15, 20]):
        ax = axes[idx]
        sub = equiv_df[equiv_df["minute"] == m].sort_values("gold_equivalent", ascending=True).copy()
        labels = sub["objective_label"] if lang == "zh" else sub["feature"].map(OBJECTIVE_LABELS_EN)
        bar_colors = [PALETTE["gold"] if v >= 1000 else PALETTE["teal"] if v >= 300 else PALETTE["slate"] for v in sub["gold_equivalent"]]
        bars = ax.barh(labels, sub["gold_equivalent"], color=bar_colors, height=0.58)
        for b in bars:
            w = b.get_width()
            offset = 55 if w >= 0 else -55
            ha = "left" if w >= 0 else "right"
            ax.text(w + offset, b.get_y() + b.get_height() / 2, f"{w:,.0f} G", va="center", ha=ha, fontsize=9.5, fontweight="bold")
        ax.axvline(0, color="#64748B", linewidth=0.9)
        ax.set_xlim(min(0, sub["gold_equivalent"].min() * 1.25), sub["gold_equivalent"].max() * 1.30)
        tag = "A" if idx == 0 else "B"
        if lang == "zh":
            ax.set_xlabel("等价团队经济（Gold Equivalent）")
            _apply_clean_style(ax, f"图 4{tag}：{m} 分钟地图资源等价经济价值", "多变量逻辑回归控制经济差后的边际胜率折算")
        else:
            ax.set_xlabel("Team Gold Equivalent (Gold)")
            _apply_clean_style(ax, f"Figure 4{tag}: Objective Gold Equivalence at {m} Min", "Marginal win-rate value controlling for team gold diff")

    path = out_dir / "04_objective_gold_equivalence.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_elemental_dragons(
    dragon_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Plot win rates with 95% confidence intervals across the 6 elemental dragon types.

    Args:
        dragon_df: Output of ``compute_elemental_dragon_impact``.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = dragon_df.sort_values("win_rate_pct", ascending=True).copy()
    labels = sub["dragon_label"] if lang == "zh" else sub["dragon_col"].map(DRAGON_LABELS_EN)

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    bars = ax.barh(
        labels,
        sub["win_rate_pct"],
        xerr=sub["ci_95_half_pp"],
        color=PALETTE["teal"],
        alpha=0.88,
        height=0.56,
        capsize=4,
        ecolor=PALETTE["navy"],
    )
    base_lbl = "50% 基准胜率" if lang == "zh" else "50% Baseline"
    ax.axvline(50.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label=base_lbl)
    for b, ci in zip(bars, sub["ci_95_half_pp"]):
        w = b.get_width()
        ax.text(w + ci + 0.5, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(45, max(sub["win_rate_pct"] + sub["ci_95_half_pp"]) + 6)
    ax.legend(loc="lower right")

    if lang == "zh":
        ax.set_xlabel("20 分钟前控下至少 1 条该元素龙时的胜率 (%) ± 95% CI")
        _apply_clean_style(ax, "图 5：六大元素亚龙控龙胜率对比（20 分钟节点）", "检验不同元素龙增益是否存在显著的数值强度偏差")
    else:
        ax.set_xlabel("Win Rate with ≥1 Drake Secured by 20 Min (%) ± 95% CI")
        _apply_clean_style(ax, "Figure 5: Elemental Drake Win-Rate Balance (20 Min)", "Comparing buff impact across all six elemental drake types")

    path = out_dir / "05_elemental_dragons.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_role_carry_sensitivity(
    role_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Plot 5-position marginal win-rate sensitivity per +1k individual gold lead.

    Args:
        role_df: Output of ``compute_role_carry_sensitivity``.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    piv = role_df.pivot(index="position", columns="minute", values="marginal_win_pp_per_1k")
    order = [r for r in ["JUNGLE", "MIDDLE", "BOTTOM", "TOP", "UTILITY"] if r in piv.index]
    piv = piv.loc[order]
    label_map = ROLE_LABELS_ZH if lang == "zh" else ROLE_LABELS_EN
    labels = [label_map.get(r, r) for r in piv.index]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["gold"]]
    for idx, m in enumerate(piv.columns):
        vals = piv[m].to_numpy()
        lbl = f"{m} 分钟" if lang == "zh" else f"{m} min"
        bars = ax.bar(x + (idx - 1) * width, vals, width=width, label=lbl, color=colors[idx % len(colors)])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.2, f"+{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, piv.max().max() * 1.25)

    if lang == "zh":
        ax.set_ylabel("单人每领先 +1,000 经济带来的胜率边际提升 (pp)")
        ax.legend(title="时间节点", frameon=True)
        _apply_clean_style(ax, "图 6：五位置对位经济领先的胜率杠杆对比（Carry 权重）", "量化相同对位经济优势在不同分路与不同时间节点对比赛胜负的撬动效率")
    else:
        ax.set_ylabel("Marginal Win-Rate Lift per +1k Lane Gold Diff (pp)")
        ax.legend(title="Timestamp", frameon=True)
        _apply_clean_style(ax, "Figure 6: Role Carry Sensitivity to Individual Gold Leads", "Win-rate leverage of a +1,000 lane gold lead across roles and match timestamps")

    path = out_dir / "06_role_carry_sensitivity.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_realtime_model_and_shap(
    model_metrics_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Path:
    """Plot LightGBM multi-timestamp ROC-AUC / Brier calibration and 15m SHAP attribution.

    Args:
        model_metrics_df: Performance metrics by match minute.
        shap_df: Global SHAP importance DataFrame at 15 minutes.
        out_dir: Output directory for saved PNG figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Path to the generated PNG figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))

    ax = axes[0]
    x = model_metrics_df["minute"]
    auc_lbl = "ROC-AUC (左轴)" if lang == "zh" else "ROC-AUC (Left Axis)"
    brier_lbl = "Brier Score 越低越准 (右轴)" if lang == "zh" else "Brier Score, Lower is Better (Right Axis)"
    ax.plot(x, model_metrics_df["roc_auc"], marker="o", linewidth=2.5, color=PALETTE["blue"], label=auc_lbl)
    for xi, yi in zip(x, model_metrics_df["roc_auc"]):
        ax.text(xi, yi + 0.012, f"{yi:.3f}", ha="center", fontsize=9, fontweight="bold", color=PALETTE["blue"])
    ax.set_ylim(0.55, 1.02)
    ax.set_xticks(x)
    ax.set_ylabel("ROC-AUC", color=PALETTE["blue"])

    ax_r = ax.twinx()
    ax_r.plot(x, model_metrics_df["brier_score"], marker="s", linestyle="--", linewidth=2.0, color=PALETTE["red"], label=brier_lbl)
    ax_r.set_ylabel("Brier Score", color=PALETTE["red"])
    ax_r.set_ylim(0.05, 0.28)
    ax_r.spines["top"].set_visible(False)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8.5, frameon=True)

    ax2 = axes[1]
    top_shap = shap_df.head(12).iloc[::-1].copy()
    feat_labels = top_shap["feature_zh"] if lang == "zh" else top_shap["feature"].map(FEATURE_LABELS_EN)
    bars = ax2.barh(feat_labels, top_shap["importance_share_pct"], color=PALETTE["teal"], height=0.62)
    for b in bars:
        w = b.get_width()
        ax2.text(w + 0.4, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, top_shap["importance_share_pct"].max() * 1.25)

    if lang == "zh":
        ax.set_xlabel("对局时间（分钟）")
        _apply_clean_style(ax, "图 7A：LightGBM 实时胜率预测性能与校准度", "随对局推进 AUC 稳步攀升、Brier 误差持续下降")
        ax2.set_xlabel("SHAP 绝对贡献占比 (%)")
        _apply_clean_style(ax2, "图 7B：15 分钟胜率预测 SHAP 全局归因 (Top 12)", "团队经济、经验、击杀与分路领先的真实边际贡献拆分")
    else:
        ax.set_xlabel("Match Timestamp (Minutes)")
        _apply_clean_style(ax, "Figure 7A: LightGBM Real-Time Win Prediction & Calibration", "ROC-AUC rises while Brier calibration error falls over match time")
        ax2.set_xlabel("Global |SHAP| Importance Share (%)")
        _apply_clean_style(ax2, "Figure 7B: 15-Min Win Prediction SHAP Attribution (Top 12)", "Marginal feature contributions across team and lane differentials")

    path = out_dir / "07_model_and_shap.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_champion_archetypes(
    champ_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    lang: Language = "zh",
) -> Dict[str, Path]:
    """Generate static PNG and offline interactive HTML scatter plots for champion archetypes.

    Args:
        champ_df: Output of ``cluster_champion_archetypes``.
        out_dir: Output directory for saved PNG and HTML figures.
        lang: Chart text language (``"zh"`` or ``"en"``).

    Returns:
        Dictionary with ``png`` and ``html`` output paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    df_plot = champ_df.copy()
    if lang == "en":
        df_plot["archetype_display"] = df_plot["archetype"].map(lambda s: ARCHETYPE_LABELS_EN.get(s, s))
    else:
        df_plot["archetype_display"] = df_plot["archetype"]

    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    palette_list = [PALETTE["blue"], PALETTE["teal"], PALETTE["gold"], PALETTE["red"]]
    archetypes = sorted(df_plot["archetype_display"].unique())

    for idx, arch in enumerate(archetypes):
        sub = df_plot[df_plot["archetype_display"] == arch]
        ax.scatter(
            sub["avg_gold_diff_15m"],
            sub["win_rate_pct"],
            s=np.clip(sub["games_15m"] / 45.0, 28, 260),
            alpha=0.78,
            color=palette_list[idx % len(palette_list)],
            edgecolors="white",
            linewidth=0.6,
            label=arch,
        )

    ax.axvline(0, color="#64748B", linestyle="--", linewidth=1.0)
    ax.axhline(50.0, color="#64748B", linestyle="--", linewidth=1.0)

    notables = pd.concat(
        [
            df_plot.nlargest(5, "win_rate_pct"),
            df_plot.nsmallest(4, "win_rate_pct"),
            df_plot.nlargest(4, "avg_gold_diff_15m"),
            df_plot.nsmallest(4, "avg_gold_diff_15m"),
        ]
    ).drop_duplicates(subset=["champion"])
    for _, row in notables.iterrows():
        ax.annotate(
            row["champion"],
            (row["avg_gold_diff_15m"], row["win_rate_pct"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            color=PALETTE["navy"],
            fontweight="bold",
        )

    if lang == "zh":
        ax.set_xlabel("15 分钟平均对位经济差（Gold）")
        ax.set_ylabel("整体胜率 (%)")
        ax.legend(title="K-Means 英雄生态聚类", loc="lower right", frameon=True, fontsize=8.5)
        _apply_clean_style(
            ax,
            "图 8：英雄前中期强度与终局胜率象限（K-Means 生态聚类）",
            "气泡大小代表出场样本量（仅统计 ≥500 场英雄），清晰区分前期雪球英雄与后期发育大核",
        )
        px_title = "英雄联盟英雄前中期强度与胜率生态象限（15 分钟）"
        px_labels = {
            "avg_gold_diff_15m": "15 分钟平均对位经济差 (Gold)",
            "win_rate_pct": "整体胜率 (%)",
            "games_15m": "出场数",
            "archetype_display": "英雄生态类型",
        }
    else:
        ax.set_xlabel("Average 15-Min Lane Gold Differential (Gold)")
        ax.set_ylabel("Overall Win Rate (%)")
        ax.legend(title="K-Means Champion Archetype", loc="lower right", frameon=True, fontsize=8.5)
        _apply_clean_style(
            ax,
            "Figure 8: Champion Early-Game Power vs. Overall Win Rate (K-Means)",
            "Bubble size indicates sample volume (champions with ≥500 games), separating early snowballers from late scalers",
        )
        px_title = "LoL Champion Power-Curve Archetypes (15m Gold Diff vs Overall Win Rate)"
        px_labels = {
            "avg_gold_diff_15m": "Avg 15m Lane Gold Diff (Gold)",
            "win_rate_pct": "Overall Win Rate (%)",
            "games_15m": "Games Played",
            "archetype_display": "Archetype",
        }

    png_path = out_dir / "08_champion_archetypes.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig_px = px.scatter(
        df_plot,
        x="avg_gold_diff_15m",
        y="win_rate_pct",
        size="games_15m",
        color="archetype_display",
        hover_name="champion",
        hover_data={"avg_xp_diff_15m": True, "avg_kda_15m": True, "games_15m": True},
        title=px_title,
        labels=px_labels,
        template="plotly_white",
    )
    fig_px.add_vline(x=0, line_dash="dash", line_color="#64748B")
    fig_px.add_hline(y=50.0, line_dash="dash", line_color="#64748B")
    html_path = out_dir / "09_champion_archetypes_interactive.html"
    fig_px.write_html(str(html_path), include_plotlyjs="cdn")

    return {"png": png_path, "html": html_path}
