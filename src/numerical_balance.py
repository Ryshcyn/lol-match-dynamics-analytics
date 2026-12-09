"""Numerical game balance analysis: snowball elasticity, objective gold equivalence,
elemental dragon impact, and 5-role carry sensitivity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from src.config import ANALYSIS_MINUTES, DRAGON_COLS, DUCKDB_PATH, ROLE_ORDER
from src.warehouse import get_connection


def compute_snowball_elasticity(
    db_path: Path = DUCKDB_PATH,
    minutes: List[int] = ANALYSIS_MINUTES,
) -> pd.DataFrame:
    """Estimate marginal win-rate gain per +1,000 team gold lead across match time.

    Fits a univariate logistic model ``P(win) = sigmoid(b0 + b1 * gold_diff_k)``
    on Blue Team snapshots (``team_id = 100``) for each timestamp to avoid
    symmetric double-counting. Evaluates marginal slope at ``gold_diff = 0``
    (``b1 * 0.25``) and predicted win probability at +2,000 and +4,000 gold.

    Args:
        db_path: Path to the DuckDB warehouse.
        minutes: List of match minute milestones to evaluate.

    Returns:
        DataFrame with snowball slope, win probabilities at +2k/+4k gold, and
        sample size per minute.
    """
    con = get_connection(db_path=db_path, read_only=True)
    try:
        df = con.execute(
            f"""
            SELECT minute, team_gold_diff, is_win
            FROM v_team_interval
            WHERE team_id = 100
              AND minute IN ({','.join(str(m) for m in minutes)})
            """
        ).fetchdf()
    finally:
        con.close()

    rows: List[Dict[str, Any]] = []
    for m in minutes:
        sub = df[df["minute"] == m]
        x = (sub["team_gold_diff"].to_numpy(dtype=float) / 1000.0).reshape(-1, 1)
        y = sub["is_win"].to_numpy(dtype=int)

        clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        clf.fit(x, y)
        b0 = float(clf.intercept_[0])
        b1 = float(clf.coef_[0][0])

        # Marginal probability gain per +1k gold at even game state (gold_diff = 0)
        p0 = float(clf.predict_proba([[0.0]])[0, 1])
        marginal_pp_per_1k = b1 * p0 * (1.0 - p0) * 100.0
        win_prob_2k = float(clf.predict_proba([[2.0]])[0, 1]) * 100.0
        win_prob_4k = float(clf.predict_proba([[4.0]])[0, 1]) * 100.0

        rows.append(
            {
                "minute": m,
                "sample_matches": int(len(sub)),
                "log_odds_per_1k_gold": round(b1, 4),
                "marginal_win_pp_per_1k_at_even": round(marginal_pp_per_1k, 2),
                "win_prob_at_plus_2k_pct": round(win_prob_2k, 2),
                "win_prob_at_plus_4k_pct": round(win_prob_4k, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_rank_lead_conversion_test(db_path: Path = DUCKDB_PATH) -> Dict[str, Any]:
    """Compare 15-minute +2,000 gold lead conversion between Apex and Emerald & Below.

    Performs a two-proportion chi-square test to verify whether Master+ players
    convert mid-game economic leads at a statistically different rate than lower
    ranks.

    Args:
        db_path: Path to the DuckDB warehouse.

    Returns:
        Dictionary containing group rates, sample counts, lift in percentage points,
        chi-square statistic, and p-value.
    """
    con = get_connection(db_path=db_path, read_only=True)
    try:
        df = con.execute(
            """
            SELECT rank_tier, is_win
            FROM v_team_interval
            WHERE minute = 15
              AND team_gold_diff >= 2000
              AND rank_tier IN ('Apex (Master+)', 'Emerald & Below')
            """
        ).fetchdf()
    finally:
        con.close()

    apex = df[df["rank_tier"] == "Apex (Master+)"]["is_win"]
    low = df[df["rank_tier"] == "Emerald & Below"]["is_win"]

    table = np.array(
        [
            [int(apex.sum()), int(len(apex) - apex.sum())],
            [int(low.sum()), int(len(low) - low.sum())],
        ]
    )
    chi2, p_val, _, _ = stats.chi2_contingency(table)
    apex_rate = float(apex.mean() * 100.0)
    low_rate = float(low.mean() * 100.0)

    return {
        "apex_samples": int(len(apex)),
        "apex_conversion_pct": round(apex_rate, 2),
        "lower_rank_samples": int(len(low)),
        "lower_rank_conversion_pct": round(low_rate, 2),
        "lift_pp": round(apex_rate - low_rate, 2),
        "chi2_stat": round(float(chi2), 4),
        "p_value": float(p_val),
    }


def compute_objective_gold_equivalence(
    db_path: Path = DUCKDB_PATH,
    minutes: Tuple[int, ...] = (15, 20),
) -> pd.DataFrame:
    """Quantify the gold-equivalent value of map objectives and XP via logistic regression.

    Fits a multivariable logistic regression on Blue Team snapshots:
    ``logit(P(win)) = b0 + b_gold * gold_diff_k + sum(b_k * objective_diff_k)``
    and derives each objective's gold equivalent as ``(b_k / b_gold) * 1000``.

    Args:
        db_path: Path to the DuckDB warehouse.
        minutes: Match minute timestamps at which to estimate equivalence.

    Returns:
        DataFrame with objective log-odds coefficients, odds ratios, and
        estimated gold-equivalent values per timestamp.
    """
    feature_specs = [
        ("team_gold_diff_k", "团队经济差 (+1,000 Gold)"),
        ("team_xp_diff_k", "团队经验差 (+1,000 XP)"),
        ("team_tower_diff", "防御塔 (+1 Tower)"),
        ("team_dragon_diff", "元素亚龙 (+1 Dragon)"),
        ("team_void_grub_diff", "虚空巢虫 (+1 Void Grub)"),
        ("team_herald_diff", "峡谷先锋 (+1 Herald)"),
        ("team_baron_diff", "纳什男爵 (+1 Baron)"),
    ]

    con = get_connection(db_path=db_path, read_only=True)
    try:
        df = con.execute(
            f"""
            SELECT
                minute,
                is_win,
                team_gold_diff / 1000.0 AS team_gold_diff_k,
                team_xp_diff / 1000.0 AS team_xp_diff_k,
                team_tower_diff,
                team_dragon_diff,
                team_void_grub_diff,
                team_herald_diff,
                team_baron_diff
            FROM v_team_interval
            WHERE team_id = 100
              AND minute IN ({','.join(str(m) for m in minutes)})
            """
        ).fetchdf()
    finally:
        con.close()

    rows: List[Dict[str, Any]] = []
    for m in minutes:
        sub = df[df["minute"] == m].dropna()
        # Exclude Baron at 15m (Baron spawns at 20m in standard matches)
        active_specs = [s for s in feature_specs if not (m < 20 and s[0] == "team_baron_diff")]
        cols = [s[0] for s in active_specs]
        x = sub[cols].to_numpy(dtype=float)
        y = sub["is_win"].to_numpy(dtype=int)

        clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
        clf.fit(x, y)
        coefs = dict(zip(cols, clf.coef_[0]))
        b_gold = float(coefs["team_gold_diff_k"])

        for col, label in active_specs:
            if col == "team_gold_diff_k":
                continue
            b_k = float(coefs[col])
            gold_eq = (b_k / b_gold) * 1000.0 if abs(b_gold) > 1e-9 else 0.0
            rows.append(
                {
                    "minute": m,
                    "feature": col,
                    "objective_label": label,
                    "log_odds_coef": round(b_k, 4),
                    "odds_ratio": round(float(np.exp(b_k)), 4),
                    "gold_equivalent": round(gold_eq, 1),
                    "sample_matches": int(len(sub)),
                }
            )
    return pd.DataFrame(rows)


def compute_elemental_dragon_impact(db_path: Path = DUCKDB_PATH, minute: int = 20) -> pd.DataFrame:
    """Compare win rates for teams securing at least one dragon of each elemental type.

    Args:
        db_path: Path to the DuckDB warehouse.
        minute: Snapshot minute to evaluate dragon control (default: 20).

    Returns:
        DataFrame with sample count, win rate, and 95% Wilson confidence interval
        for each of the 6 elemental dragon types.
    """
    con = get_connection(db_path=db_path, read_only=True)
    try:
        cols_sql = ", ".join(DRAGON_COLS.keys())
        df = con.execute(
            f"""
            SELECT is_win, {cols_sql}
            FROM v_team_interval
            WHERE minute = {minute}
            """
        ).fetchdf()
    finally:
        con.close()

    rows: List[Dict[str, Any]] = []
    for col, label in DRAGON_COLS.items():
        sub = df[df[col] >= 1]["is_win"]
        n = int(len(sub))
        if n == 0:
            continue
        p = float(sub.mean())
        se = float(np.sqrt(p * (1.0 - p) / n))
        rows.append(
            {
                "dragon_col": col,
                "dragon_label": label,
                "samples": n,
                "win_rate_pct": round(p * 100.0, 2),
                "ci_95_half_pp": round(1.96 * se * 100.0, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("win_rate_pct", ascending=False).reset_index(drop=True)


def compute_role_carry_sensitivity(
    db_path: Path = DUCKDB_PATH,
    minutes: Tuple[int, ...] = (10, 15, 20),
) -> pd.DataFrame:
    """Quantify per-role marginal win-rate impact of individual +1,000 gold lead.

    Fits a logistic regression of ``is_win ~ individual_gold_diff_k`` separately
    for each of the 5 standard League of Legends positions at each timestamp.

    Args:
        db_path: Path to the DuckDB warehouse.
        minutes: Match timestamps to evaluate role carry sensitivity.

    Returns:
        DataFrame indexed by minute and position with marginal win-rate lift (pp)
        per +1,000 individual gold lead and win rate when ahead by >= +1,000 gold.
    """
    con = get_connection(db_path=db_path, read_only=True)
    try:
        df = con.execute(
            f"""
            SELECT
                f.minute,
                p.position,
                f.gold_diff,
                CASE WHEN p.team_id = m.winning_team THEN 1 ELSE 0 END AS is_win
            FROM fact_interval f
            JOIN dim_participant p ON f.participant_pk = p.participant_pk
            JOIN dim_match m ON f.match_id = m.match_id
            WHERE f.minute IN ({','.join(str(m) for m in minutes)})
              AND p.position IN ('TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY')
            """
        ).fetchdf()
    finally:
        con.close()

    rows: List[Dict[str, Any]] = []
    for m in minutes:
        for role in ROLE_ORDER:
            sub = df[(df["minute"] == m) & (df["position"] == role)]
            x = (sub["gold_diff"].to_numpy(dtype=float) / 1000.0).reshape(-1, 1)
            y = sub["is_win"].to_numpy(dtype=int)

            clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
            clf.fit(x, y)
            b1 = float(clf.coef_[0][0])
            p0 = float(clf.predict_proba([[0.0]])[0, 1])
            marginal_pp = b1 * p0 * (1.0 - p0) * 100.0

            ahead = sub[sub["gold_diff"] >= 1000]["is_win"]
            wr_ahead = float(ahead.mean() * 100.0) if len(ahead) > 0 else np.nan

            rows.append(
                {
                    "minute": m,
                    "position": role,
                    "samples": int(len(sub)),
                    "marginal_win_pp_per_1k": round(marginal_pp, 2),
                    "win_rate_ahead_1k_pct": round(wr_ahead, 2),
                    "ahead_1k_samples": int(len(ahead)),
                }
            )
    return pd.DataFrame(rows)
