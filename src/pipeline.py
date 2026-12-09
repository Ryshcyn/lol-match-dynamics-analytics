"""End-to-end analytics pipeline orchestrating warehouse ETL, SQL metrics,
numerical balance diagnostics, LightGBM+SHAP modeling, and chart export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from src.config import DATA_PROCESSED_DIR, DUCKDB_PATH, FIGURES_DIR, FIGURES_EN_DIR, METRICS_SUMMARY_PATH, REPORTS_DIR
from src.modeling import cluster_champion_archetypes, train_realtime_win_models
from src.numerical_balance import (
    compute_elemental_dragon_impact,
    compute_objective_gold_equivalence,
    compute_rank_lead_conversion_test,
    compute_role_carry_sensitivity,
    compute_snowball_elasticity,
)
from src.visualization import (
    plot_champion_archetypes,
    plot_elemental_dragons,
    plot_objective_gold_equivalence,
    plot_rank_lead_conversion,
    plot_realtime_model_and_shap,
    plot_role_carry_sensitivity,
    plot_snowball_elasticity,
    plot_snowball_heatmap,
)
from src.warehouse import build_warehouse, run_sql_file


def run_pipeline(db_path: Path = DUCKDB_PATH) -> Dict[str, Any]:
    """Execute the full analytics workflow and persist structured summaries & figures.

    Args:
        db_path: Path to the DuckDB warehouse file.

    Returns:
        Dictionary containing all reproducible KPI, balance, and modeling metrics.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Building 5-table DuckDB warehouse & auditing data quality...")
    audit = build_warehouse(db_path=db_path)

    print("[2/6] Running SQL analytical layers (snowball, objectives, champion/item meta)...")
    rank_summary_df, snowball_matrix_df, rank_conversion_df = run_sql_file("02_snowball_and_rank.sql", db_path=db_path)
    objective_wr_df, role_ahead_df = run_sql_file("03_objective_and_lane.sql", db_path=db_path)
    champ_top_df, item_top_df = run_sql_file("04_champion_and_item_meta.sql", db_path=db_path)

    print("[3/6] Computing numerical balance metrics (elasticity, gold equivalence, dragons, roles)...")
    elasticity_df = compute_snowball_elasticity(db_path=db_path)
    rank_test = compute_rank_lead_conversion_test(db_path=db_path)
    equiv_df = compute_objective_gold_equivalence(db_path=db_path)
    dragon_df = compute_elemental_dragon_impact(db_path=db_path)
    role_sens_df = compute_role_carry_sensitivity(db_path=db_path)

    print("[4/6] Training multi-timestamp LightGBM win models, SHAP attribution & K-Means clustering...")
    model_metrics_df, shap_df = train_realtime_win_models(db_path=db_path)
    champ_clusters_df, cluster_summary = cluster_champion_archetypes(db_path=db_path)

    print("[5/6] Exporting publication-grade bilingual figures (ZH & EN: 16 PNG + 2 interactive HTML)...")
    for lang, target_dir in [("zh", FIGURES_DIR), ("en", FIGURES_EN_DIR)]:
        plot_snowball_heatmap(snowball_matrix_df, out_dir=target_dir, lang=lang)
        plot_snowball_elasticity(elasticity_df, out_dir=target_dir, lang=lang)
        plot_rank_lead_conversion(rank_conversion_df, out_dir=target_dir, lang=lang)
        plot_objective_gold_equivalence(equiv_df, out_dir=target_dir, lang=lang)
        plot_elemental_dragons(dragon_df, out_dir=target_dir, lang=lang)
        plot_role_carry_sensitivity(role_sens_df, out_dir=target_dir, lang=lang)
        plot_realtime_model_and_shap(model_metrics_df, shap_df, out_dir=target_dir, lang=lang)
        plot_champion_archetypes(champ_clusters_df, out_dir=target_dir, lang=lang)

    print("[6/6] Saving dashboard aggregate tables & metrics_summary.json...")
    agg_dir = DATA_PROCESSED_DIR / "dashboard"
    agg_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "rank_summary": rank_summary_df,
        "snowball_matrix": snowball_matrix_df,
        "rank_conversion": rank_conversion_df,
        "objective_wr": objective_wr_df,
        "elasticity": elasticity_df,
        "gold_equivalence": equiv_df,
        "elemental_dragons": dragon_df,
        "role_sensitivity": role_sens_df,
        "model_metrics": model_metrics_df,
        "shap_importance": shap_df,
        "champion_clusters": champ_clusters_df,
        "item_spikes": item_top_df,
    }.items():
        frame.to_parquet(agg_dir / f"{name}.parquet", index=False)

    summary: Dict[str, Any] = {
        "data_audit": audit,
        "rank_summary": rank_summary_df.to_dict(orient="records"),
        "rank_lead_conversion_test": rank_test,
        "snowball_elasticity": elasticity_df.to_dict(orient="records"),
        "objective_gold_equivalence": equiv_df.to_dict(orient="records"),
        "elemental_dragons_20m": dragon_df.to_dict(orient="records"),
        "role_carry_sensitivity": role_sens_df.to_dict(orient="records"),
        "model_metrics": model_metrics_df.to_dict(orient="records"),
        "shap_top_15_at_15m": shap_df.to_dict(orient="records"),
        "champion_clustering_summary": cluster_summary,
        "top_10_item_spikes_15m": item_top_df.head(10).to_dict(orient="records"),
    }
    METRICS_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Pipeline complete! Summary saved to {METRICS_SUMMARY_PATH}")
    return summary


def main() -> None:
    """Parse CLI arguments and launch the analytics pipeline."""
    parser = argparse.ArgumentParser(description="Run LoL 2026 Match Dynamics & Numerical Balance Pipeline.")
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH, help="Path to DuckDB warehouse file.")
    args = parser.parse_args()
    run_pipeline(db_path=args.db)


if __name__ == "__main__":
    main()
