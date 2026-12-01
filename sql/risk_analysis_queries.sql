-- Risk analysis queries on fact_loans (PostgreSQL; see sql/schema.sql).
-- Each query starts with a `-- name:` line so credit_risk.warehouse.read_sql_queries
-- can run it by name. Queries restricted to split = 'test' describe the out-of-time
-- vintages the champion never saw during training or calibration.

-- name: default_rate_by_vintage_and_term
-- Business question: how has the realised default rate moved across issue-year
-- vintages, separately for 36- and 60-month loans, and does the mean PD follow it?
SELECT
    EXTRACT(YEAR FROM issue_d)::int AS vintage_year,
    term,
    COUNT(*) AS loans,
    ROUND(100.0 * AVG(target_default), 2) AS default_rate_pct,
    ROUND(100 * AVG(pd)::numeric, 2) AS mean_pd_pct
FROM fact_loans
GROUP BY vintage_year, term
ORDER BY vintage_year, term;

-- name: calibration_by_grade
-- Business question: is the model calibrated within each LendingClub grade, i.e.
-- does the mean predicted PD match the realised default rate on the test vintages?
SELECT
    grade,
    COUNT(*) AS loans,
    ROUND(100 * AVG(pd)::numeric, 2) AS mean_pd_pct,
    ROUND(100.0 * AVG(target_default), 2) AS default_rate_pct,
    ROUND(AVG(target_default) / NULLIF(AVG(pd)::numeric, 0), 3) AS realised_to_predicted
FROM fact_loans
WHERE split = 'test'
GROUP BY grade
ORDER BY grade;

-- name: decision_policy_summary_test
-- Business question: on the out-of-time test vintages, what share of applicants
-- would each decision tier receive, and how often did those loans actually default?
SELECT
    decision,
    COUNT(*) AS loans,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
    ROUND(100.0 * AVG(target_default), 1) AS default_rate_pct,
    ROUND(100 * AVG(pd)::numeric, 1) AS mean_pd_pct
FROM fact_loans
WHERE split = 'test'
GROUP BY decision
ORDER BY array_position(ARRAY['Approve', 'Manual Review', 'Reject'], decision);

-- name: band_monotonicity_test
-- Business question: on the test vintages, does the realised default rate increase
-- with every step up in risk band (the property a band scale must have)?
WITH bands AS (
    SELECT
        risk_band,
        array_position(ARRAY['Very Low', 'Low', 'Medium', 'High', 'Very High'], risk_band)
            AS band_order,
        COUNT(*) AS loans,
        SUM(COUNT(*)) OVER () AS total_loans,
        AVG(target_default) AS default_rate,
        AVG(pd) AS mean_pd,
        MIN(pd) AS min_pd,
        MAX(pd) AS max_pd
    FROM fact_loans
    WHERE split = 'test'
    GROUP BY risk_band
)
SELECT
    risk_band,
    loans,
    ROUND(100.0 * loans / total_loans, 1) AS share_pct,
    ROUND(100 * default_rate, 2) AS default_rate_pct,
    ROUND(100 * mean_pd::numeric, 2) AS mean_pd_pct,
    ROUND(min_pd::numeric, 4) AS min_pd,
    ROUND(max_pd::numeric, 4) AS max_pd,
    COALESCE(default_rate > LAG(default_rate) OVER (ORDER BY band_order), TRUE)
        AS riskier_than_previous_band
FROM bands
ORDER BY band_order;

-- name: default_rate_by_purpose_and_home_ownership
-- Business question: which loan purposes and housing situations carry the highest
-- realised default rate, and is the model's PD ranking them the same way?
SELECT
    CASE WHEN GROUPING(purpose) = 0 THEN 'purpose' ELSE 'home_ownership' END AS dimension,
    COALESCE(purpose, home_ownership) AS segment,
    COUNT(*) AS loans,
    ROUND(100.0 * AVG(target_default), 2) AS default_rate_pct,
    ROUND(100 * AVG(pd)::numeric, 2) AS mean_pd_pct
FROM fact_loans
GROUP BY GROUPING SETS ((purpose), (home_ownership))
ORDER BY dimension, default_rate_pct DESC;

-- name: riskiest_and_safest_segments
-- Business question: which sub-grade x purpose segments, with at least 500 loans,
-- have the highest and the lowest realised default rates?
WITH segments AS (
    SELECT
        sub_grade,
        purpose,
        COUNT(*) AS loans,
        AVG(target_default) AS default_rate,
        AVG(pd) AS mean_pd
    FROM fact_loans
    GROUP BY sub_grade, purpose
    HAVING COUNT(*) >= 500
),
ranked AS (
    SELECT
        *,
        RANK() OVER (ORDER BY default_rate DESC) AS riskiest_rank,
        RANK() OVER (ORDER BY default_rate ASC) AS safest_rank
    FROM segments
)
SELECT
    CASE WHEN riskiest_rank <= 5 THEN 'highest risk' ELSE 'lowest risk' END AS segment_type,
    sub_grade,
    purpose,
    loans,
    ROUND(100 * default_rate, 2) AS default_rate_pct,
    ROUND(100 * mean_pd::numeric, 2) AS mean_pd_pct
FROM ranked
WHERE riskiest_rank <= 5 OR safest_rank <= 5
ORDER BY default_rate DESC;
