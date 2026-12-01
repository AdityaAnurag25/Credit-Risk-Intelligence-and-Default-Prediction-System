-- Portfolio monitoring queries on fact_loans (PostgreSQL; see sql/schema.sql).
-- They cover the whole modelled portfolio (all splits). Each query starts with a
-- `-- name:` line so credit_risk.warehouse.read_sql_queries can run it by name.

-- name: exposure_by_risk_band
-- Business question: how are loan count and funded exposure spread across the risk
-- bands, and what rate are we charging in each? Bands are listed lowest risk first.
SELECT
    risk_band,
    COUNT(*) AS loans,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS loan_share_pct,
    ROUND(SUM(loan_amnt), 0) AS total_exposure,
    ROUND(100.0 * SUM(loan_amnt) / SUM(SUM(loan_amnt)) OVER (), 2) AS exposure_share_pct,
    ROUND(AVG(int_rate), 2) AS avg_int_rate
FROM fact_loans
GROUP BY risk_band
ORDER BY array_position(ARRAY['Very Low', 'Low', 'Medium', 'High', 'Very High'], risk_band);

-- name: dti_segmentation
-- Business question: does default risk rise with the borrower's debt-to-income
-- ratio, and does the model's PD track that rise?
SELECT
    CASE
        WHEN dti IS NULL THEN 'Missing'
        WHEN dti < 10 THEN 'Low (<10)'
        WHEN dti < 20 THEN 'Moderate (10-20)'
        WHEN dti < 30 THEN 'High (20-30)'
        ELSE 'Very High (30+)'
    END AS dti_segment,
    COUNT(*) AS loans,
    ROUND(100.0 * AVG(target_default), 2) AS default_rate_pct,
    ROUND(100 * AVG(pd)::numeric, 2) AS mean_pd_pct
FROM fact_loans
GROUP BY dti_segment
ORDER BY MIN(COALESCE(dti, 'Infinity'::double precision));

-- name: pd_vs_default_by_band
-- Business question: within each risk band, is the predicted PD in line with the
-- default rate the portfolio actually realised?
SELECT
    risk_band,
    COUNT(*) AS loans,
    ROUND(100 * AVG(pd)::numeric, 2) AS mean_pd_pct,
    ROUND(100.0 * AVG(target_default), 2) AS default_rate_pct,
    ROUND(100.0 * AVG(target_default) - 100 * AVG(pd)::numeric, 2) AS gap_pct_points
FROM fact_loans
GROUP BY risk_band
ORDER BY array_position(ARRAY['Very Low', 'Low', 'Medium', 'High', 'Very High'], risk_band);
