-- Reporting warehouse for the credit risk model (PostgreSQL).
--
-- One row per loan in the champion's modelled window (mature vintages only), scored
-- with the committed champion. Filled by `make load-db`
-- (credit_risk.warehouse.load_scored_loans), which truncates and appends and never
-- alters this table, so this file is the single definition of its columns.
--
-- Only application-time fields are stored: no post-issuance (leaky) columns, no free
-- text and no geographic fields. Idempotent: safe to run against an existing database.

CREATE TABLE IF NOT EXISTS fact_loans (
    -- Row position of the loan in the raw loan.csv (the export has no usable loan id).
    loan_id                 BIGINT PRIMARY KEY,
    issue_d                 DATE NOT NULL,

    -- Loan and borrower attributes at application time
    term                    TEXT NOT NULL,
    grade                   TEXT NOT NULL,
    sub_grade               TEXT NOT NULL,
    loan_amnt               NUMERIC(12, 2) NOT NULL,
    int_rate                NUMERIC(6, 2) NOT NULL,
    installment             NUMERIC(12, 2) NOT NULL,
    annual_inc              NUMERIC(14, 2),
    dti                     DOUBLE PRECISION,
    revol_util              DOUBLE PRECISION,
    emp_length              TEXT,
    home_ownership          TEXT NOT NULL,
    purpose                 TEXT NOT NULL,
    verification_status     TEXT NOT NULL,

    -- Engineered reporting features (credit_risk.features)
    income_to_loan_ratio    DOUBLE PRECISION,
    installment_to_income   DOUBLE PRECISION,
    revol_bal_to_income     DOUBLE PRECISION,
    credit_history_years    DOUBLE PRECISION,
    credit_exposure_score   DOUBLE PRECISION,
    dti_bucket              TEXT,
    revol_util_bucket       TEXT,
    loan_size_bucket        TEXT,
    employment_stability    TEXT,

    -- Outcome and model output
    target_default          SMALLINT NOT NULL CHECK (target_default IN (0, 1)),
    pd                      DOUBLE PRECISION NOT NULL CHECK (pd BETWEEN 0 AND 1),
    risk_band               TEXT NOT NULL
        CHECK (risk_band IN ('Very Low', 'Low', 'Medium', 'High', 'Very High')),
    decision                TEXT NOT NULL
        CHECK (decision IN ('Approve', 'Manual Review', 'Reject')),
    split                   TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    model_version           TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fact_loans_issue_d ON fact_loans (issue_d);
CREATE INDEX IF NOT EXISTS idx_fact_loans_split ON fact_loans (split);
CREATE INDEX IF NOT EXISTS idx_fact_loans_risk_band ON fact_loans (risk_band);
CREATE INDEX IF NOT EXISTS idx_fact_loans_decision ON fact_loans (decision);
