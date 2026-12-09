"""DuckDB relational warehouse builder, data quality auditor, and SQL runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import duckdb
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DUCKDB_PATH, PROJECT_ROOT, SQL_DIR


def get_connection(db_path: Path = DUCKDB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Create and return a DuckDB connection.

    Args:
        db_path: Path to the DuckDB database file.
        read_only: Whether to open the database in read-only mode.

    Returns:
        An active DuckDB connection instance.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path), read_only=read_only)


def _split_sql_statements(sql_text: str) -> List[str]:
    """Split a multi-statement SQL script into individual executable statements.

    Args:
        sql_text: Raw SQL file contents.

    Returns:
        List of non-empty SQL statements stripped of leading/trailing whitespace.
    """
    statements: List[str] = []
    buffer: List[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or not stripped:
            continue
        buffer.append(line)
        if stripped.endswith(";"):
            stmt = "\n".join(buffer).strip().rstrip(";").strip()
            if stmt:
                statements.append(stmt)
            buffer = []
    tail = "\n".join(buffer).strip().rstrip(";").strip()
    if tail:
        statements.append(tail)
    return statements


def build_warehouse(db_path: Path = DUCKDB_PATH) -> Dict[str, Any]:
    """Build the 5-table relational warehouse and run data quality checks.

    Executes ``sql/01_build_warehouse.sql`` relative to the project root, then
    audits table row counts, foreign-key join coverage, date boundaries, and
    position cleanliness.

    Args:
        db_path: Destination path for the DuckDB database file.

    Returns:
        Dictionary containing warehouse row counts and data quality audit metrics.
    """
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sql_script = (SQL_DIR / "01_build_warehouse.sql").read_text(encoding="utf-8")
    # Resolve relative data/raw paths to absolute paths so execution is cwd-independent.
    raw_abs = str((PROJECT_ROOT / "data" / "raw").resolve())
    sql_script = sql_script.replace("data/raw/", f"{raw_abs}/")

    con = get_connection(db_path=db_path, read_only=False)
    try:
        for stmt in _split_sql_statements(sql_script):
            con.execute(stmt)

        audit: Dict[str, Any] = {}
        for tbl in ["dim_match", "dim_participant", "dim_champion", "dim_item", "fact_interval"]:
            audit[f"{tbl}_rows"] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        fk_total, fk_matched = con.execute(
            """
            SELECT COUNT(*), COUNT(p.participant_pk)
            FROM fact_interval f
            LEFT JOIN dim_participant p
              ON f.participant_pk = p.participant_pk
             AND f.match_id = p.match_id
            """
        ).fetchone()
        audit["fk_join_coverage_pct"] = round(100.0 * fk_matched / fk_total, 4) if fk_total else 0.0

        min_dt, max_dt, n_patches, blue_wr, avg_dur = con.execute(
            """
            SELECT
                STRFTIME(MIN(game_date), '%Y-%m-%d'),
                STRFTIME(MAX(game_date), '%Y-%m-%d'),
                COUNT(DISTINCT game_version),
                ROUND(100.0 * AVG(CASE WHEN winning_team = 100 THEN 1.0 ELSE 0.0 END), 2),
                ROUND(AVG(game_duration_min), 2)
            FROM dim_match
            """
        ).fetchone()
        audit["date_min"] = min_dt
        audit["date_max"] = max_dt
        audit["distinct_patches"] = int(n_patches)
        audit["overall_blue_win_rate_pct"] = float(blue_wr)
        audit["overall_avg_duration_min"] = float(avg_dur)

        unknown_pos = int(
            con.execute("SELECT COUNT(*) FROM dim_participant WHERE position = 'UNKNOWN'").fetchone()[0]
        )
        audit["unknown_position_rows"] = unknown_pos
        audit["unknown_position_pct"] = round(100.0 * unknown_pos / audit["dim_participant_rows"], 4)
        return audit
    finally:
        con.close()


def run_sql_file(sql_filename: str, db_path: Path = DUCKDB_PATH) -> List[pd.DataFrame]:
    """Execute all SELECT statements in a SQL file and return DataFrames.

    Args:
        sql_filename: Filename inside ``sql/`` (e.g. ``02_snowball_and_rank.sql``).
        db_path: Path to the DuckDB database file.

    Returns:
        List of DataFrames corresponding to each SQL query in the file.
    """
    sql_text = (SQL_DIR / sql_filename).read_text(encoding="utf-8")
    statements = _split_sql_statements(sql_text)
    con = get_connection(db_path=db_path, read_only=True)
    try:
        return [con.execute(stmt).fetchdf() for stmt in statements]
    finally:
        con.close()
