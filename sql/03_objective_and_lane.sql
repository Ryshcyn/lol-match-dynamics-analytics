-- =============================================================================
-- 03_objective_and_lane.sql
-- Purpose : Evaluate win-rate lift of neutral objectives (Void Grubs, Heralds,
--           Elemental Dragons, Towers, Baron) and lane-level carry impact
--           across the 5 League of Legends roles.
-- =============================================================================

-- Q1: Objective Control Advantage at 15 min & 20 min
SELECT
    minute,
    'Tower Advantage (>=+1)' AS objective_type,
    COUNT(*) AS sample_teams,
    ROUND(100.0 * AVG(is_win), 2) AS win_rate_pct
FROM v_team_interval
WHERE minute IN (15, 20) AND team_tower_diff >= 1
GROUP BY minute

UNION ALL
SELECT
    minute,
    'Dragon Advantage (>=+1)' AS objective_type,
    COUNT(*) AS sample_teams,
    ROUND(100.0 * AVG(is_win), 2) AS win_rate_pct
FROM v_team_interval
WHERE minute IN (15, 20) AND team_dragon_diff >= 1
GROUP BY minute

UNION ALL
SELECT
    minute,
    'Void Grubs Advantage (>=+2)' AS objective_type,
    COUNT(*) AS sample_teams,
    ROUND(100.0 * AVG(is_win), 2) AS win_rate_pct
FROM v_team_interval
WHERE minute IN (15, 20) AND team_void_grub_diff >= 2
GROUP BY minute

UNION ALL
SELECT
    minute,
    'Herald Control (>=1)' AS objective_type,
    COUNT(*) AS sample_teams,
    ROUND(100.0 * AVG(is_win), 2) AS win_rate_pct
FROM v_team_interval
WHERE minute IN (15, 20) AND team_herald_diff >= 1
GROUP BY minute

UNION ALL
SELECT
    minute,
    'Baron Control (>=1)' AS objective_type,
    COUNT(*) AS sample_teams,
    ROUND(100.0 * AVG(is_win), 2) AS win_rate_pct
FROM v_team_interval
WHERE minute IN (20, 25) AND team_baron_diff >= 1
GROUP BY minute
ORDER BY minute, win_rate_pct DESC;

-- Q2: Role Carry Impact at 15 min (Individual Gold Lead >= +1000 vs Opponent)
SELECT
    p.position,
    COUNT(*) AS ahead_1k_samples,
    ROUND(100.0 * AVG(CASE WHEN p.team_id = m.winning_team THEN 1.0 ELSE 0.0 END), 2) AS win_rate_when_ahead_1k_pct,
    ROUND(AVG(f.gold_diff), 1) AS avg_gold_diff,
    ROUND(AVG(f.xp_diff), 1) AS avg_xp_diff
FROM fact_interval f
JOIN dim_participant p ON f.participant_pk = p.participant_pk
JOIN dim_match m ON f.match_id = m.match_id
WHERE f.minute = 15
  AND p.position <> 'UNKNOWN'
  AND f.gold_diff >= 1000
GROUP BY p.position
ORDER BY win_rate_when_ahead_1k_pct DESC;
