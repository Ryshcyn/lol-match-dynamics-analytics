-- =============================================================================
-- 02_snowball_and_rank.sql
-- Purpose : Analyze macro match balance (Blue vs Red side), match duration by
--           rank tier, and the Snowball Win-Rate Matrix (minute x gold_diff).
-- Note    : Queries use Blue Team (team_id = 100) only to avoid symmetric
--           double-counting of each match.
-- =============================================================================

-- Q1: Side Balance & Match Duration by Rank Tier
SELECT
    rank_tier,
    COUNT(*) AS matches,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS match_share_pct,
    ROUND(AVG(game_duration_min), 2) AS avg_duration_min,
    ROUND(MEDIAN(game_duration_min), 2) AS median_duration_min,
    ROUND(100.0 * AVG(CASE WHEN winning_team = 100 THEN 1.0 ELSE 0.0 END), 2) AS blue_win_rate_pct
FROM dim_match
GROUP BY rank_tier
ORDER BY matches DESC;

-- Q2: Snowball Matrix (Blue Team Win Rate by Minute x Gold Differential Bucket)
SELECT
    minute,
    CASE
        WHEN team_gold_diff < -5000 THEN '1. <-5k'
        WHEN team_gold_diff < -3000 THEN '2. -5k to -3k'
        WHEN team_gold_diff < -1500 THEN '3. -3k to -1.5k'
        WHEN team_gold_diff < -500  THEN '4. -1.5k to -0.5k'
        WHEN team_gold_diff <= 500  THEN '5. -0.5k to +0.5k'
        WHEN team_gold_diff <= 1500 THEN '6. +0.5k to +1.5k'
        WHEN team_gold_diff <= 3000 THEN '7. +1.5k to +3k'
        WHEN team_gold_diff <= 5000 THEN '8. +3k to +5k'
        ELSE '9. >+5k'
    END AS gold_bucket,
    COUNT(*) AS sample_matches,
    ROUND(100.0 * AVG(is_win), 2) AS win_rate_pct
FROM v_team_interval
WHERE team_id = 100
  AND minute IN (5, 10, 15, 20, 25)
GROUP BY minute, gold_bucket
ORDER BY minute, gold_bucket;

-- Q3: High-ELO vs Lower-ELO Lead Conversion (Team Leading by >= +2000 Gold at 15 min)
SELECT
    rank_tier,
    COUNT(*) AS leading_matches_at_15m,
    ROUND(100.0 * AVG(is_win), 2) AS lead_conversion_win_rate_pct,
    ROUND(AVG(game_duration_min), 2) AS avg_closeout_duration_min
FROM v_team_interval
WHERE minute = 15
  AND team_gold_diff >= 2000
  AND rank_tier <> 'Unranked'
GROUP BY rank_tier
ORDER BY lead_conversion_win_rate_pct DESC;
