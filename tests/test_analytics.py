"""Unit tests verifying warehouse integrity, statistical invariants, and metric bounds."""

from __future__ import annotations

import json
import unittest

from src.config import FIGURES_DIR, FIGURES_EN_DIR, METRICS_SUMMARY_PATH


class TestAnalyticsOutputs(unittest.TestCase):
    """Validate reproducible pipeline outputs and analytical invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        if not METRICS_SUMMARY_PATH.exists():
            raise unittest.SkipTest("Run `python -m src.pipeline` before executing output tests.")
        cls.summary = json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))

    def test_warehouse_join_integrity(self) -> None:
        """Foreign key join between fact_interval and dim_participant must be 100%."""
        audit = self.summary["data_audit"]
        self.assertGreater(audit["fact_interval_rows"], 2_000_000)
        self.assertEqual(audit["fk_join_coverage_pct"], 100.0)
        self.assertGreater(audit["overall_blue_win_rate_pct"], 45.0)
        self.assertLess(audit["overall_blue_win_rate_pct"], 55.0)

    def test_snowball_win_probability_bounds(self) -> None:
        """Leading by +4k gold must yield higher predicted win rate than +2k gold at all times."""
        for row in self.summary["snowball_elasticity"]:
            self.assertGreater(row["win_prob_at_plus_4k_pct"], row["win_prob_at_plus_2k_pct"])
            self.assertGreater(row["win_prob_at_plus_2k_pct"], 50.0)
            self.assertLessEqual(row["win_prob_at_plus_4k_pct"], 100.0)

    def test_model_auc_monotonically_improves_over_time(self) -> None:
        """Win-prediction ROC-AUC at 25m must substantially exceed 5m ROC-AUC."""
        metrics = {r["minute"]: r for r in self.summary["model_metrics"]}
        self.assertGreater(metrics[25]["roc_auc"], metrics[5]["roc_auc"] + 0.15)
        self.assertLess(metrics[25]["brier_score"], metrics[5]["brier_score"])

    def test_shap_shares_sum_to_100(self) -> None:
        """Global SHAP feature importance shares should sum to ~100%."""
        total_share = sum(r["importance_share_pct"] for r in self.summary["shap_top_15_at_15m"])
        self.assertAlmostEqual(total_share, 100.0, delta=0.5)

    def test_all_figures_generated(self) -> None:
        """Verify all 8 PNG charts and 1 interactive HTML artifact exist in both ZH and EN."""
        expected = [
            "01_snowball_heatmap.png",
            "02_snowball_elasticity.png",
            "03_rank_lead_conversion.png",
            "04_objective_gold_equivalence.png",
            "05_elemental_dragons.png",
            "06_role_carry_sensitivity.png",
            "07_model_and_shap.png",
            "08_champion_archetypes.png",
            "09_champion_archetypes_interactive.html",
        ]
        for folder in (FIGURES_DIR, FIGURES_EN_DIR):
            for fn in expected:
                self.assertTrue((folder / fn).exists(), f"Missing figure: {folder / fn}")


if __name__ == "__main__":
    unittest.main()
