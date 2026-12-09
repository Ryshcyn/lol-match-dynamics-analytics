-- =============================================================================
-- 01_build_warehouse.sql
-- Purpose : Build the 5-table relational analytics warehouse and team-interval
--           analytical view from raw League of Legends Ranked CSV files.
-- Schema  :
--   dim_match        : 39,954 ranked matches (queue_id = 420)
--   dim_participant  : 399,540 player-match records (PK: participant_pk)
--   dim_champion     : 173 champion reference records
--   dim_item         : 635 item reference records
--   fact_interval    : 2,108,090 five-minute player telemetry snapshots
--   v_team_interval  : Deduplicated team-level view (1 row per match x team x minute)
-- =============================================================================

CREATE OR REPLACE TABLE dim_champion AS
SELECT
    CAST(ChampionId AS INTEGER) AS champion_id,
    TRIM(ChampionName) AS champion_name
FROM read_csv_auto('data/raw/ChampionTbl.csv');

CREATE OR REPLACE TABLE dim_item AS
SELECT
    CAST(ItemID AS INTEGER) AS item_id,
    TRIM(ItemName) AS item_name
FROM read_csv_auto('data/raw/ItemTbl.csv');

CREATE OR REPLACE TABLE dim_match AS
SELECT
    match_id,
    CAST(game_duration AS INTEGER) AS game_duration_sec,
    ROUND(game_duration / 60.0, 2) AS game_duration_min,
    CAST(patch_version AS INTEGER) AS season_major,
    game_version,
    CAST(winning_team AS INTEGER) AS winning_team,
    CAST(game_date AS TIMESTAMP) AS game_date,
    STRFTIME(CAST(game_date AS TIMESTAMP), '%Y-%m') AS game_month,
    game_mode,
    CAST(queue_id AS INTEGER) AS queue_id,
    region,
    COALESCE(NULLIF(TRIM(average_rank), ''), 'UNRANKED') AS average_rank,
    CASE
        WHEN average_rank IN ('CHALLENGER', 'GRANDMASTER', 'MASTER') THEN 'Apex (Master+)'
        WHEN average_rank = 'DIAMOND' THEN 'Diamond'
        WHEN average_rank IN ('EMERALD', 'PLATINUM', 'GOLD', 'SILVER', 'BRONZE', 'IRON') THEN 'Emerald & Below'
        ELSE 'Unranked'
    END AS rank_tier,
    blue_bans,
    red_bans
FROM read_csv_auto('data/raw/matches.csv');

CREATE OR REPLACE TABLE dim_participant AS
SELECT
    CAST(id AS BIGINT) AS participant_pk,
    match_id,
    CAST(participant_id AS INTEGER) AS slot_id,
    CAST(team_id AS INTEGER) AS team_id,
    TRIM(champion) AS champion,
    CASE
        WHEN individual_position IN ('TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY') THEN individual_position
        ELSE 'UNKNOWN'
    END AS position
FROM read_csv_auto('data/raw/processed_summoner_data.csv');

CREATE OR REPLACE TABLE fact_interval AS
SELECT
    CAST(id AS BIGINT) AS interval_id,
    match_id,
    CAST(player_id AS BIGINT) AS participant_pk,
    CAST(minute AS INTEGER) AS minute,
    CAST(current_gold AS INTEGER) AS current_gold,
    CAST(total_gold AS INTEGER) AS total_gold,
    CAST(cs AS INTEGER) AS cs,
    CAST(jungle_cs AS INTEGER) AS jungle_cs,
    CAST(cs + jungle_cs AS INTEGER) AS total_cs,
    CAST(xp AS INTEGER) AS xp,
    CAST(level AS INTEGER) AS level,
    CAST(kills AS INTEGER) AS kills,
    CAST(deaths AS INTEGER) AS deaths,
    CAST(assists AS INTEGER) AS assists,
    CAST(item_0 AS INTEGER) AS item_0,
    CAST(item_1 AS INTEGER) AS item_1,
    CAST(item_2 AS INTEGER) AS item_2,
    CAST(item_3 AS INTEGER) AS item_3,
    CAST(item_4 AS INTEGER) AS item_4,
    CAST(item_5 AS INTEGER) AS item_5,
    CAST(team_kills AS INTEGER) AS team_kills,
    CAST(team_inhibitors AS INTEGER) AS team_inhibitors,
    CAST(team_towers AS INTEGER) AS team_towers,
    CAST(team_dragons_fire AS INTEGER) AS team_dragons_fire,
    CAST(team_dragons_water AS INTEGER) AS team_dragons_water,
    CAST(team_dragons_earth AS INTEGER) AS team_dragons_earth,
    CAST(team_dragons_air AS INTEGER) AS team_dragons_air,
    CAST(team_dragons_chemtech AS INTEGER) AS team_dragons_chemtech,
    CAST(team_dragons_hextech AS INTEGER) AS team_dragons_hextech,
    CAST(team_dragons AS INTEGER) AS team_dragons,
    CAST(team_barons AS INTEGER) AS team_barons,
    CAST(team_void_grubs AS INTEGER) AS team_void_grubs,
    CAST(team_heralds AS INTEGER) AS team_heralds,
    CAST(gold_diff AS INTEGER) AS gold_diff,
    CAST(xp_diff AS INTEGER) AS xp_diff,
    CAST(team_gold_diff AS INTEGER) AS team_gold_diff
FROM read_csv_auto('data/raw/intervals.csv');

-- Team-level deduplicated snapshot view (1 row per match_id x team_id x minute)
-- Uses Blue team vs Red team self-join to compute exact team-level differentials.
CREATE OR REPLACE VIEW v_team_interval AS
WITH team_agg AS (
    SELECT
        f.match_id,
        p.team_id,
        f.minute,
        m.winning_team,
        CASE WHEN p.team_id = m.winning_team THEN 1 ELSE 0 END AS is_win,
        m.average_rank,
        m.rank_tier,
        m.game_duration_min,
        m.game_month,
        SUM(f.total_gold) AS team_total_gold,
        SUM(f.xp) AS team_total_xp,
        SUM(f.total_cs) AS team_total_cs,
        SUM(f.kills) AS sum_kills,
        SUM(f.deaths) AS sum_deaths,
        SUM(f.assists) AS sum_assists,
        MAX(f.team_kills) AS team_kills,
        MAX(f.team_towers) AS team_towers,
        MAX(f.team_inhibitors) AS team_inhibitors,
        MAX(f.team_dragons) AS team_dragons,
        MAX(f.team_dragons_fire) AS team_dragons_fire,
        MAX(f.team_dragons_water) AS team_dragons_water,
        MAX(f.team_dragons_earth) AS team_dragons_earth,
        MAX(f.team_dragons_air) AS team_dragons_air,
        MAX(f.team_dragons_chemtech) AS team_dragons_chemtech,
        MAX(f.team_dragons_hextech) AS team_dragons_hextech,
        MAX(f.team_barons) AS team_barons,
        MAX(f.team_void_grubs) AS team_void_grubs,
        MAX(f.team_heralds) AS team_heralds,
        ANY_VALUE(f.team_gold_diff) AS team_gold_diff
    FROM fact_interval f
    JOIN dim_participant p ON f.participant_pk = p.participant_pk
    JOIN dim_match m ON f.match_id = m.match_id
    GROUP BY
        f.match_id, p.team_id, f.minute, m.winning_team,
        m.average_rank, m.rank_tier, m.game_duration_min, m.game_month
)
SELECT
    a.*,
    a.team_total_xp - b.team_total_xp AS team_xp_diff,
    a.team_total_cs - b.team_total_cs AS team_cs_diff,
    a.team_kills - b.team_kills AS team_kill_diff,
    a.team_towers - b.team_towers AS team_tower_diff,
    a.team_inhibitors - b.team_inhibitors AS team_inhibitor_diff,
    a.team_dragons - b.team_dragons AS team_dragon_diff,
    a.team_barons - b.team_barons AS team_baron_diff,
    a.team_void_grubs - b.team_void_grubs AS team_void_grub_diff,
    a.team_heralds - b.team_heralds AS team_herald_diff
FROM team_agg a
JOIN team_agg b
  ON a.match_id = b.match_id
 AND a.minute = b.minute
 AND a.team_id <> b.team_id;
