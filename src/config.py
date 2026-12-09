"""Project-wide configuration, paths, and visual styling constants."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
SQL_DIR: Path = PROJECT_ROOT / "sql"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
FIGURES_EN_DIR: Path = REPORTS_DIR / "figures_en"

DUCKDB_PATH: Path = DATA_PROCESSED_DIR / "lol_analytics.duckdb"
METRICS_SUMMARY_PATH: Path = REPORTS_DIR / "metrics_summary.json"

RANDOM_SEED: int = 42
ANALYSIS_MINUTES: List[int] = [5, 10, 15, 20, 25]
MIN_CHAMPION_GAMES: int = 500
MIN_ITEM_COMPLETIONS: int = 1000

PALETTE: Dict[str, str] = {
    "navy": "#0F172A",
    "blue": "#1D4ED8",
    "red": "#DC2626",
    "gold": "#D97706",
    "teal": "#0D9488",
    "purple": "#7C3AED",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "bg": "#FFFFFF",
}

ROLE_ORDER: List[str] = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
ROLE_LABELS_ZH: Dict[str, str] = {
    "TOP": "上单 (TOP)",
    "JUNGLE": "打野 (JUNGLE)",
    "MIDDLE": "中单 (MIDDLE)",
    "BOTTOM": "下路 (BOTTOM)",
    "UTILITY": "辅助 (UTILITY)",
}
ROLE_LABELS_EN: Dict[str, str] = {
    "TOP": "Top",
    "JUNGLE": "Jungle",
    "MIDDLE": "Mid",
    "BOTTOM": "Bot (ADC)",
    "UTILITY": "Support",
}

DRAGON_COLS: Dict[str, str] = {
    "team_dragons_fire": "炼狱亚龙 (Fire)",
    "team_dragons_water": "海洋亚龙 (Water)",
    "team_dragons_earth": "山脉亚龙 (Earth)",
    "team_dragons_air": "云端亚龙 (Air)",
    "team_dragons_hextech": "海克斯亚龙 (Hextech)",
    "team_dragons_chemtech": "炼金亚龙 (Chemtech)",
}
DRAGON_LABELS_EN: Dict[str, str] = {
    "team_dragons_fire": "Infernal Drake",
    "team_dragons_water": "Ocean Drake",
    "team_dragons_earth": "Mountain Drake",
    "team_dragons_air": "Cloud Drake",
    "team_dragons_hextech": "Hextech Drake",
    "team_dragons_chemtech": "Chemtech Drake",
}
