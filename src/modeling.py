"""Machine learning win-probability modeling, SHAP attribution, and champion clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ANALYSIS_MINUTES, DUCKDB_PATH, MIN_CHAMPION_GAMES, RANDOM_SEED
from src.warehouse import get_connection

MODEL_FEATURES: List[str] = [
    "team_gold_diff",
    "team_xp_diff",
    "team_cs_diff",
    "team_kill_diff",
    "team_tower_diff",
    "team_inhibitor_diff",
    "team_dragon_diff",
    "team_void_grub_diff",
    "team_herald_diff",
    "team_baron_diff",
    "top_gold_diff",
    "jg_gold_diff",
    "mid_gold_diff",
    "bot_gold_diff",
    "sup_gold_diff",
]

FEATURE_LABELS_ZH: Dict[str, str] = {
    "team_gold_diff": "团队经济差",
    "team_xp_diff": "团队经验差",
    "team_cs_diff": "团队补刀差",
    "team_kill_diff": "团队击杀差",
    "team_tower_diff": "防御塔差",
    "team_inhibitor_diff": "水晶差",
    "team_dragon_diff": "小龙数差",
    "team_void_grub_diff": "虚空巢虫差",
    "team_herald_diff": "峡谷先锋差",
    "team_baron_diff": "纳什男爵差",
    "top_gold_diff": "上单对位经济差",
    "jg_gold_diff": "打野对位经济差",
    "mid_gold_diff": "中单对位经济差",
    "bot_gold_diff": "下路对位经济差",
    "sup_gold_diff": "辅助对位经济差",
}


def _load_team_modeling_dataset(db_path: Path = DUCKDB_PATH) -> pd.DataFrame:
    """Load Blue-team feature table enriched with 5-role lane gold differentials.

    Uses Blue Team (``team_id = 100``) exclusively so every match appears at
    most once per timestamp, preventing symmetric leakage.

    Args:
        db_path: Path to the DuckDB warehouse.

    Returns:
        DataFrame with ``match_id``, ``minute``, ``is_win``, and ``MODEL_FEATURES``.
    """
    con = get_connection(db_path=db_path, read_only=True)
    try:
        df = con.execute(
            f"""
            WITH lane_diffs AS (
                SELECT
                    f.match_id,
                    f.minute,
                    MAX(CASE WHEN p.position = 'TOP'     THEN f.gold_diff END) AS top_gold_diff,
                    MAX(CASE WHEN p.position = 'JUNGLE'  THEN f.gold_diff END) AS jg_gold_diff,
                    MAX(CASE WHEN p.position = 'MIDDLE'  THEN f.gold_diff END) AS mid_gold_diff,
                    MAX(CASE WHEN p.position = 'BOTTOM'  THEN f.gold_diff END) AS bot_gold_diff,
                    MAX(CASE WHEN p.position = 'UTILITY' THEN f.gold_diff END) AS sup_gold_diff
                FROM fact_interval f
                JOIN dim_participant p ON f.participant_pk = p.participant_pk
                WHERE p.team_id = 100
                  AND f.minute IN ({','.join(str(m) for m in ANALYSIS_MINUTES)})
                GROUP BY f.match_id, f.minute
            )
            SELECT
                t.match_id,
                t.minute,
                t.is_win,
                t.team_gold_diff,
                t.team_xp_diff,
                t.team_cs_diff,
                t.team_kill_diff,
                t.team_tower_diff,
                t.team_inhibitor_diff,
                t.team_dragon_diff,
                t.team_void_grub_diff,
                t.team_herald_diff,
                t.team_baron_diff,
                COALESCE(l.top_gold_diff, 0) AS top_gold_diff,
                COALESCE(l.jg_gold_diff, 0)  AS jg_gold_diff,
                COALESCE(l.mid_gold_diff, 0) AS mid_gold_diff,
                COALESCE(l.bot_gold_diff, 0) AS bot_gold_diff,
                COALESCE(l.sup_gold_diff, 0) AS sup_gold_diff
            FROM v_team_interval t
            LEFT JOIN lane_diffs l
              ON t.match_id = l.match_id
             AND t.minute = l.minute
            WHERE t.team_id = 100
              AND t.minute IN ({','.join(str(m) for m in ANALYSIS_MINUTES)})
            """
        ).fetchdf()
    finally:
        con.close()
    return df


def train_realtime_win_models(
    db_path: Path = DUCKDB_PATH,
    shap_minute: int = 15,
    shap_sample_size: int = 3000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train LightGBM win-probability classifiers across match timestamps and compute SHAP.

    Splits matches 80/20 at the ``match_id`` level (stratified by outcome) so
    no match appears in both train and test sets across any timestamp. Evaluates
    ROC-AUC, Accuracy, LogLoss, and Brier Score at each 5-minute interval, and
    computes global SHAP TreeExplainer attributions at ``shap_minute``.

    Args:
        db_path: Path to the DuckDB warehouse.
        shap_minute: Timestamp at which to compute SHAP global feature importance.
        shap_sample_size: Max test rows used for fast exact TreeSHAP attribution.

    Returns:
        Tuple of ``(metrics_df, shap_df)`` where ``metrics_df`` summarizes model
        performance by minute and ``shap_df`` ranks features by mean ``|SHAP|``.
    """
    df = _load_team_modeling_dataset(db_path=db_path)

    match_outcomes = df.groupby("match_id", as_index=False)["is_win"].first()
    train_ids, test_ids = train_test_split(
        match_outcomes["match_id"],
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=match_outcomes["is_win"],
    )
    train_id_set = set(train_ids)
    test_id_set = set(test_ids)

    metric_rows: List[Dict[str, Any]] = []
    shap_df = pd.DataFrame()

    for m in ANALYSIS_MINUTES:
        sub = df[df["minute"] == m]
        tr = sub[sub["match_id"].isin(train_id_set)]
        te = sub[sub["match_id"].isin(test_id_set)]

        X_tr = tr[MODEL_FEATURES]
        y_tr = tr["is_win"].to_numpy(dtype=int)
        X_te = te[MODEL_FEATURES]
        y_te = te["is_win"].to_numpy(dtype=int)

        model = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.85,
            subsample=0.85,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        probs = np.clip(model.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
        preds = (probs >= 0.5).astype(int)

        metric_rows.append(
            {
                "minute": m,
                "train_matches": int(len(tr)),
                "test_matches": int(len(te)),
                "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
                "accuracy_pct": round(float(accuracy_score(y_te, preds) * 100.0), 2),
                "log_loss": round(float(log_loss(y_te, probs)), 4),
                "brier_score": round(float(brier_score_loss(y_te, probs)), 4),
            }
        )

        if m == shap_minute:
            sample_n = min(shap_sample_size, len(X_te))
            X_shap = X_te.sample(n=sample_n, random_state=RANDOM_SEED)
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_shap)
            if isinstance(sv, list):
                sv = sv[1]
            mean_abs = np.abs(sv).mean(axis=0)
            total_abs = float(mean_abs.sum())
            shap_df = (
                pd.DataFrame(
                    {
                        "feature": MODEL_FEATURES,
                        "feature_zh": [FEATURE_LABELS_ZH[f] for f in MODEL_FEATURES],
                        "mean_abs_shap": np.round(mean_abs, 4),
                        "importance_share_pct": np.round(100.0 * mean_abs / total_abs, 2),
                    }
                )
                .sort_values("mean_abs_shap", ascending=False)
                .reset_index(drop=True)
            )

    return pd.DataFrame(metric_rows), shap_df


def cluster_champion_archetypes(
    db_path: Path = DUCKDB_PATH,
    min_games: int = MIN_CHAMPION_GAMES,
    n_clusters: int = 4,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Cluster champions into power-curve archetypes using K-Means at 15 minutes.

    Groups champions with at least ``min_games`` 15-minute samples based on
    early lane gold differential, XP differential, KDA, and overall win rate,
    then assigns interpretable archetype labels derived from cluster centroids.

    Args:
        db_path: Path to the DuckDB warehouse.
        min_games: Minimum 15-minute sample size required for inclusion.
        n_clusters: Number of K-Means archetypes (default: 4).

    Returns:
        Tuple of ``(champion_clusters_df, cluster_summary_dict)``.
    """
    con = get_connection(db_path=db_path, read_only=True)
    try:
        df = con.execute(
            f"""
            SELECT
                p.champion,
                COUNT(*) AS games_15m,
                ROUND(AVG(f.gold_diff), 1) AS avg_gold_diff_15m,
                ROUND(AVG(f.xp_diff), 1) AS avg_xp_diff_15m,
                ROUND(AVG((f.kills + f.assists) / GREATEST(f.deaths, 1.0)), 2) AS avg_kda_15m,
                ROUND(100.0 * AVG(CASE WHEN p.team_id = m.winning_team THEN 1.0 ELSE 0.0 END), 2) AS win_rate_pct
            FROM fact_interval f
            JOIN dim_participant p ON f.participant_pk = p.participant_pk
            JOIN dim_match m ON f.match_id = m.match_id
            WHERE f.minute = 15
            GROUP BY p.champion
            HAVING COUNT(*) >= {min_games}
            """
        ).fetchdf()
    finally:
        con.close()

    cluster_cols = ["avg_gold_diff_15m", "avg_xp_diff_15m", "avg_kda_15m", "win_rate_pct"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cluster_cols])

    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=20)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))
    df["cluster_id"] = labels

    # Assign human-readable archetype names deterministically from centroid coordinates
    centroids = (
        df.groupby("cluster_id")[["avg_gold_diff_15m", "win_rate_pct"]]
        .mean()
        .reset_index()
    )
    med_gold = float(centroids["avg_gold_diff_15m"].median())
    med_wr = float(centroids["win_rate_pct"].median())

    archetype_map: Dict[int, str] = {}
    used_names: Dict[str, int] = {}
    for _, row in centroids.iterrows():
        cid = int(row["cluster_id"])
        g = float(row["avg_gold_diff_15m"])
        w = float(row["win_rate_pct"])
        if g >= med_gold and w >= med_wr:
            base = "前期强势版本之子 (Early Snowballers)"
        elif g < med_gold and w >= med_wr:
            base = "中后期发力大核 (Late Scalers)"
        elif g >= med_gold and w < med_wr:
            base = "对线强势难终结 (Lane-Only Bullies)"
        else:
            base = "弱势/高难度英雄 (Underperforming)"
        count = used_names.get(base, 0)
        used_names[base] = count + 1
        archetype_map[cid] = base if count == 0 else f"{base} #{count + 1}"

    df["archetype"] = df["cluster_id"].map(archetype_map)
    summary = {
        "champions_clustered": int(len(df)),
        "n_clusters": n_clusters,
        "silhouette_score": round(sil, 4),
        "archetype_counts": df["archetype"].value_counts().to_dict(),
    }
    return df.sort_values("win_rate_pct", ascending=False).reset_index(drop=True), summary
