-- =============================================================================
-- 04_champion_and_item_meta.sql
-- Purpose : Identify champion power-curve archetypes (Early Snowballers vs
--           Late Scalers) and evaluate core completed item timing via SQL
--           window functions.
-- =============================================================================

-- Q1: Champion Early-Lead vs Overall Win-Rate Profile (Min 500 matches)
WITH champ_15m AS (
    SELECT
        p.champion,
        COUNT(*) AS games_15m,
        ROUND(AVG(f.gold_diff), 1) AS avg_gold_diff_15m,
        ROUND(AVG(f.xp_diff), 1) AS avg_xp_diff_15m,
        ROUND(100.0 * AVG(CASE WHEN p.team_id = m.winning_team THEN 1.0 ELSE 0.0 END), 2) AS win_rate_pct
    FROM fact_interval f
    JOIN dim_participant p ON f.participant_pk = p.participant_pk
    JOIN dim_match m ON f.match_id = m.match_id
    WHERE f.minute = 15
    GROUP BY p.champion
    HAVING COUNT(*) >= 500
)
SELECT
    champion,
    games_15m,
    avg_gold_diff_15m,
    avg_xp_diff_15m,
    win_rate_pct,
    RANK() OVER (ORDER BY avg_gold_diff_15m DESC) AS early_lane_rank,
    RANK() OVER (ORDER BY win_rate_pct DESC) AS win_rate_rank
FROM champ_15m
ORDER BY win_rate_pct DESC
LIMIT 25;

-- Q2: Top Completed Item Power Spikes at 15 min (Unpivoting item_0..item_5)
WITH unpivoted_items AS (
    SELECT f.match_id, p.team_id, m.winning_team, f.item_0 AS item_id FROM fact_interval f JOIN dim_participant p ON f.participant_pk = p.participant_pk JOIN dim_match m ON f.match_id = m.match_id WHERE f.minute = 15 AND f.item_0 >= 3000
    UNION ALL
    SELECT f.match_id, p.team_id, m.winning_team, f.item_1 AS item_id FROM fact_interval f JOIN dim_participant p ON f.participant_pk = p.participant_pk JOIN dim_match m ON f.match_id = m.match_id WHERE f.minute = 15 AND f.item_1 >= 3000
    UNION ALL
    SELECT f.match_id, p.team_id, m.winning_team, f.item_2 AS item_id FROM fact_interval f JOIN dim_participant p ON f.participant_pk = p.participant_pk JOIN dim_match m ON f.match_id = m.match_id WHERE f.minute = 15 AND f.item_2 >= 3000
    UNION ALL
    SELECT f.match_id, p.team_id, m.winning_team, f.item_3 AS item_id FROM fact_interval f JOIN dim_participant p ON f.participant_pk = p.participant_pk JOIN dim_match m ON f.match_id = m.match_id WHERE f.minute = 15 AND f.item_3 >= 3000
    UNION ALL
    SELECT f.match_id, p.team_id, m.winning_team, f.item_4 AS item_id FROM fact_interval f JOIN dim_participant p ON f.participant_pk = p.participant_pk JOIN dim_match m ON f.match_id = m.match_id WHERE f.minute = 15 AND f.item_4 >= 3000
    UNION ALL
    SELECT f.match_id, p.team_id, m.winning_team, f.item_5 AS item_id FROM fact_interval f JOIN dim_participant p ON f.participant_pk = p.participant_pk JOIN dim_match m ON f.match_id = m.match_id WHERE f.minute = 15 AND f.item_5 >= 3000
)
SELECT
    u.item_id,
    i.item_name,
    COUNT(*) AS completions_by_15m,
    ROUND(100.0 * AVG(CASE WHEN u.team_id = u.winning_team THEN 1.0 ELSE 0.0 END), 2) AS win_rate_pct
FROM unpivoted_items u
JOIN dim_item i ON u.item_id = i.item_id
WHERE i.item_name NOT IN ('Boots', 'Ionian Boots of Lucidity', 'Berserker''s Greaves', 'Plated Steelcaps', 'Mercury''s Treads', 'Sorcerer''s Shoes', 'Boots of Swiftness', 'Symbiotic Soles', 'Synchronized Souls')
GROUP BY u.item_id, i.item_name
HAVING COUNT(*) >= 1000
ORDER BY win_rate_pct DESC
LIMIT 20;
