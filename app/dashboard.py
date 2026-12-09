"""Interactive Streamlit + Plotly BI Dashboard for LoL 2026 Match Dynamics Analytics.

Launch with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGG_DIR = PROJECT_ROOT / "data" / "processed" / "dashboard"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "metrics_summary.json"


@st.cache_data
def load_dashboard_data() -> tuple[Dict, Dict[str, pd.DataFrame]]:
    """Load pre-aggregated dashboard tables and metrics summary from disk.

    Returns:
        Tuple of ``(summary_dict, tables_dict)`` for sub-second dashboard rendering.
    """
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    tables: Dict[str, pd.DataFrame] = {}
    for p in sorted(AGG_DIR.glob("*.parquet")):
        tables[p.stem] = pd.read_parquet(p)
    return summary, tables


def main() -> None:
    """Render the 3-tab interactive BI dashboard in Streamlit."""
    st.set_page_config(
        page_title="LoL 2026 Match Dynamics & Numerical Balance BI",
        page_icon="📊",
        layout="wide",
    )

    if not SUMMARY_PATH.exists() or not AGG_DIR.exists():
        st.error("未检测到分析汇总结果，请先在项目根目录运行 `python -m src.pipeline`。")
        return

    summary, tables = load_dashboard_data()
    audit = summary["data_audit"]

    st.title("英雄联盟（LoL）排位对局动态与数值平衡分析看板")
    st.caption(
        f"数据覆盖：{audit['date_min']} 至 {audit['date_max']} · "
        f"{audit['distinct_patches']} 个版本 · {audit['dim_match_rows']:,} 场单双排 · "
        f"{audit['fact_interval_rows']:,} 条 5 分钟时间轴快照（外键匹配率 {audit['fk_join_coverage_pct']:.0f}%）"
    )

    # Top KPI strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("总排位对局数", f"{audit['dim_match_rows']:,}")
    c2.metric("时间轴快照数", f"{audit['fact_interval_rows'] / 1e6:.2f}M")
    c3.metric("平均对局时长", f"{audit['overall_avg_duration_min']:.2f} min")
    c4.metric("蓝色方总胜率", f"{audit['overall_blue_win_rate_pct']:.2f}%")
    m15_auc = next(r["roc_auc"] for r in summary["model_metrics"] if r["minute"] == 15)
    c5.metric("15 分钟预测 AUC", f"{m15_auc:.4f}")

    tab1, tab2, tab3 = st.tabs(
        ["📈 宏观滚雪球与分段差异", "⚖️ 地图资源等价经济与分路权重", "🤖 实时胜率模型与英雄生态聚类"]
    )

    with tab1:
        st.subheader("滚雪球胜率矩阵（时间节点 × 团队经济差）")
        sm = tables["snowball_matrix"]
        piv = sm.pivot(index="gold_bucket", columns="minute", values="win_rate_pct").sort_index(ascending=False)
        piv.index = [i.split(". ", 1)[1] if ". " in i else i for i in piv.index]
        fig_hm = px.imshow(
            piv,
            text_auto=".1f",
            color_continuous_scale="RdBu",
            color_continuous_midpoint=50.0,
            labels={"x": "对局时间（分钟）", "y": "团队经济差区间", "color": "蓝色方胜率 (%)"},
            aspect="auto",
        )
        fig_hm.update_layout(height=440)
        st.plotly_chart(fig_hm, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("经济滚雪球边际弹性")
            el = tables["elasticity"]
            fig_el = go.Figure()
            fig_el.add_trace(
                go.Bar(
                    x=el["minute"],
                    y=el["marginal_win_pp_per_1k_at_even"],
                    name="均势每 +1k 经济胜率增益 (pp)",
                    marker_color="#1D4ED8",
                )
            )
            fig_el.update_layout(xaxis_title="对局时间（分钟）", yaxis_title="边际胜率提升 (pp)", height=360)
            st.plotly_chart(fig_el, use_container_width=True)

        with col_r:
            st.subheader("各分段 15 分钟 +2k 经济优势转化率")
            rc = tables["rank_conversion"]
            fig_rc = px.bar(
                rc,
                x="rank_tier",
                y="lead_conversion_win_rate_pct",
                text="lead_conversion_win_rate_pct",
                color="rank_tier",
                labels={"rank_tier": "分段层级", "lead_conversion_win_rate_pct": "优势转化胜率 (%)"},
            )
            fig_rc.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_rc.update_layout(yaxis_range=[70, 92], showlegend=False, height=360)
            st.plotly_chart(fig_rc, use_container_width=True)

    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("地图资源等价经济价值（Gold Equivalent）")
            sel_min = st.radio("选择评估时间节点", [15, 20], horizontal=True)
            eq = tables["gold_equivalence"]
            eq_sub = eq[eq["minute"] == sel_min].sort_values("gold_equivalent", ascending=True)
            fig_eq = px.bar(
                eq_sub,
                x="gold_equivalent",
                y="objective_label",
                orientation="h",
                text="gold_equivalent",
                color="gold_equivalent",
                color_continuous_scale="Tealgrn",
                labels={"gold_equivalent": "等价团队经济 (Gold)", "objective_label": "地图资源 / 指标"},
            )
            fig_eq.update_traces(texttemplate="%{text:,.0f} G", textposition="outside")
            fig_eq.update_layout(coloraxis_showscale=False, height=390)
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_b:
            st.subheader("六大元素亚龙控龙胜率（20 分钟）")
            dr = tables["elemental_dragons"].sort_values("win_rate_pct", ascending=True)
            fig_dr = px.bar(
                dr,
                x="win_rate_pct",
                y="dragon_label",
                error_x="ci_95_half_pp",
                orientation="h",
                text="win_rate_pct",
                labels={"win_rate_pct": "控龙胜率 (%)", "dragon_label": "元素龙类型"},
            )
            fig_dr.update_traces(texttemplate="%{text:.2f}%", textposition="inside")
            fig_dr.update_layout(xaxis_range=[55, 72], height=390)
            st.plotly_chart(fig_dr, use_container_width=True)

        st.subheader("五位置对位经济领先的胜率杠杆（Carry 权重）")
        rs = tables["role_sensitivity"]
        fig_rs = px.bar(
            rs,
            x="position",
            y="marginal_win_pp_per_1k",
            color=rs["minute"].astype(str) + " min",
            barmode="group",
            labels={"position": "分路位置", "marginal_win_pp_per_1k": "每 +1k 对位经济胜率增益 (pp)", "color": "时间节点"},
        )
        fig_rs.update_layout(height=360)
        st.plotly_chart(fig_rs, use_container_width=True)

    with tab3:
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.subheader("LightGBM 实时胜率预测性能")
            mm = tables["model_metrics"]
            fig_mm = go.Figure()
            fig_mm.add_trace(go.Scatter(x=mm["minute"], y=mm["roc_auc"], mode="lines+markers+text", text=mm["roc_auc"].round(3), textposition="top center", name="ROC-AUC"))
            fig_mm.add_trace(go.Scatter(x=mm["minute"], y=mm["accuracy_pct"] / 100.0, mode="lines+markers", name="Accuracy"))
            fig_mm.update_layout(xaxis_title="对局时间（分钟）", yaxis_title="指标得分", yaxis_range=[0.55, 1.0], height=380)
            st.plotly_chart(fig_mm, use_container_width=True)

        with col_m2:
            st.subheader("15 分钟胜率预测 SHAP 全局归因")
            sh = tables["shap_importance"].head(10).iloc[::-1]
            fig_sh = px.bar(
                sh,
                x="importance_share_pct",
                y="feature_zh",
                orientation="h",
                text="importance_share_pct",
                labels={"importance_share_pct": "SHAP 贡献占比 (%)", "feature_zh": "特征"},
            )
            fig_sh.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_sh.update_layout(height=380)
            st.plotly_chart(fig_sh, use_container_width=True)

        st.subheader("英雄前中期强度与终局胜率象限（K-Means 聚类）")
        cc = tables["champion_clusters"]
        selected_arch = st.multiselect(
            "按英雄生态类型筛选",
            options=sorted(cc["archetype"].unique()),
            default=sorted(cc["archetype"].unique()),
        )
        cc_view = cc[cc["archetype"].isin(selected_arch)]
        fig_cc = px.scatter(
            cc_view,
            x="avg_gold_diff_15m",
            y="win_rate_pct",
            size="games_15m",
            color="archetype",
            hover_name="champion",
            hover_data={"avg_xp_diff_15m": True, "avg_kda_15m": True, "games_15m": True},
            labels={"avg_gold_diff_15m": "15 分钟平均对位经济差 (Gold)", "win_rate_pct": "整体胜率 (%)"},
        )
        fig_cc.add_vline(x=0, line_dash="dash", line_color="#64748B")
        fig_cc.add_hline(y=50.0, line_dash="dash", line_color="#64748B")
        fig_cc.update_layout(height=460)
        st.plotly_chart(fig_cc, use_container_width=True)


if __name__ == "__main__":
    main()
