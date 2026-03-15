-- ============================================================
-- Migration 003 — Phase 9 additions
-- Natural Hazards Insurance Advisor
--
-- Adds:
--   1. RR2.0 scoring columns on nfip.flood_claims
--   2. Precomputed aggregate views for richer risk scoring
--   3. FEMA integration tables (flood zones, CRS, disasters)
--   4. P&C evaluation schema
-- ============================================================

-- ── 1. RR2.0 columns on flood_claims ────────────────────────
ALTER TABLE nfip.flood_claims
    ADD COLUMN IF NOT EXISTS rr20_risk_rating     TEXT,        -- A/B/C/D/E band from RR2.0
    ADD COLUMN IF NOT EXISTS rr20_premium_tier    TEXT,        -- low/moderate/high/very_high
    ADD COLUMN IF NOT EXISTS rr20_chg_direction   TEXT,        -- increase/decrease/neutral
    ADD COLUMN IF NOT EXISTS rr20_pct_change      NUMERIC(6,2); -- % premium change from legacy

COMMENT ON COLUMN nfip.flood_claims.rr20_risk_rating IS
    'FEMA Risk Rating 2.0 band. Derived from claim metadata where available.';

-- ── 2. Precomputed aggregate views ──────────────────────────

-- County-level flood stats (replaces slow per-query aggregation)
CREATE MATERIALIZED VIEW IF NOT EXISTS nfip.county_flood_stats AS
SELECT
    f.county_fips,
    f.state,
    COUNT(*)                                                      AS total_claims,
    COUNT(DISTINCT f.year_of_loss)                                AS years_with_claims,
    MIN(f.year_of_loss)                                           AS first_claim_year,
    MAX(f.year_of_loss)                                           AS last_claim_year,
    ROUND(COUNT(*) / NULLIF(COUNT(DISTINCT f.year_of_loss),0)::NUMERIC, 2)
                                                                  AS avg_claims_per_year,
    ROUND(AVG(f.amount_paid_on_building_claim +
              COALESCE(f.amount_paid_on_contents_claim,0)), 2)    AS avg_total_payout,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (
        ORDER BY f.amount_paid_on_building_claim +
                 COALESCE(f.amount_paid_on_contents_claim,0)
    )::NUMERIC, 2)                                                AS median_total_payout,
    ROUND(MAX(f.amount_paid_on_building_claim +
              COALESCE(f.amount_paid_on_contents_claim,0)), 2)    AS max_single_claim,
    SUM(f.amount_paid_on_building_claim +
        COALESCE(f.amount_paid_on_contents_claim,0))              AS total_loss_dollars,
    -- Recency score: weight recent years more heavily
    ROUND(SUM(
        CASE
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 1  THEN 1.0
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 3  THEN 0.85
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 5  THEN 0.70
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 10 THEN 0.50
            ELSE 0.30
        END
    )::NUMERIC, 2)                                                AS recency_weighted_claims
FROM nfip.flood_claims f
GROUP BY f.county_fips, f.state;

CREATE UNIQUE INDEX IF NOT EXISTS county_flood_stats_fips_idx
    ON nfip.county_flood_stats (county_fips);

-- National percentile ranks for flood scoring
CREATE MATERIALIZED VIEW IF NOT EXISTS nfip.county_flood_percentiles AS
SELECT
    county_fips,
    state,
    avg_claims_per_year,
    median_total_payout,
    recency_weighted_claims,
    -- Percentile rank among all counties with any claims
    ROUND(
        PERCENT_RANK() OVER (ORDER BY avg_claims_per_year)   * 100
    )::INT                                                        AS freq_percentile,
    ROUND(
        PERCENT_RANK() OVER (ORDER BY median_total_payout)   * 100
    )::INT                                                        AS severity_percentile,
    ROUND(
        PERCENT_RANK() OVER (ORDER BY recency_weighted_claims) * 100
    )::INT                                                        AS composite_percentile
FROM nfip.county_flood_stats;

CREATE UNIQUE INDEX IF NOT EXISTS county_flood_pct_fips_idx
    ON nfip.county_flood_percentiles (county_fips);

-- County-level USGS earthquake stats
CREATE MATERIALIZED VIEW IF NOT EXISTS hazard.county_eq_stats AS
SELECT
    county_fips,
    COUNT(*)                                                  AS total_events,
    COUNT(DISTINCT EXTRACT(YEAR FROM event_time))             AS years_with_events,
    ROUND(COUNT(*) / NULLIF(
        EXTRACT(YEAR FROM NOW()) - MIN(EXTRACT(YEAR FROM event_time)) + 1, 0
    )::NUMERIC, 3)                                            AS annual_freq,
    ROUND(MAX(mag)::NUMERIC, 2)                               AS max_magnitude,
    ROUND(AVG(mag)::NUMERIC, 3)                               AS avg_magnitude,
    ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY mag)::NUMERIC, 2)
                                                              AS p90_magnitude
FROM hazard.earthquake_events
WHERE county_fips IS NOT NULL
GROUP BY county_fips;

CREATE UNIQUE INDEX IF NOT EXISTS county_eq_stats_fips_idx
    ON hazard.county_eq_stats (county_fips);

-- County-level NOAA storm stats
CREATE MATERIALIZED VIEW IF NOT EXISTS hazard.county_storm_stats AS
SELECT
    state_fips || county_fips                                 AS county_fips,
    event_type,
    COUNT(*)                                                  AS total_events,
    ROUND(COUNT(*) / NULLIF(
        EXTRACT(YEAR FROM NOW()) - MIN(EXTRACT(YEAR FROM begin_date_time)) + 1, 0
    )::NUMERIC, 3)                                            AS annual_freq,
    SUM(COALESCE(damage_property_num, 0) +
        COALESCE(damage_crops_num, 0))                        AS total_damage_dollars,
    SUM(COALESCE(deaths_direct, 0) +
        COALESCE(deaths_indirect, 0))                         AS total_deaths
FROM hazard.storm_events
WHERE state_fips IS NOT NULL
GROUP BY state_fips || county_fips, event_type;

CREATE INDEX IF NOT EXISTS county_storm_stats_fips_idx
    ON hazard.county_storm_stats (county_fips);

-- ── 3. FEMA integration tables ──────────────────────────────
CREATE SCHEMA IF NOT EXISTS fema;

-- Flood zone classification cache (from FEMA Map Service Center API)
CREATE TABLE IF NOT EXISTS fema.flood_zones (
    fips_code           TEXT NOT NULL,
    flood_zone          TEXT NOT NULL,           -- AE, X, VE, AO, etc.
    zone_description    TEXT,
    sfha_tf             BOOLEAN,                 -- Special Flood Hazard Area
    static_bfe          NUMERIC(7,2),            -- Base Flood Elevation (ft)
    depth               NUMERIC(5,2),            -- AO zone depth
    velocity            TEXT,                    -- V zone velocity
    ar_revert           TEXT,                    -- AR zone reversion info
    source_citation     TEXT,
    fetched_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at          TIMESTAMPTZ NOT NULL DEFAULT NOW() + INTERVAL '30 days',
    PRIMARY KEY (fips_code, flood_zone)
);

-- Community Rating System discounts by community
CREATE TABLE IF NOT EXISTS fema.crs_communities (
    community_id        TEXT PRIMARY KEY,        -- FEMA community number
    community_name      TEXT NOT NULL,
    state               TEXT NOT NULL,
    county_fips         TEXT,
    crs_class           INT CHECK (crs_class BETWEEN 1 AND 10),
    discount_pct_sfha   INT,                     -- % discount in SFHA (class 1=45%, 10=0%)
    discount_pct_non_sfha INT,                   -- % discount outside SFHA
    class_effective_date DATE,
    last_verified       DATE,
    fetched_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS crs_county_fips_idx ON fema.crs_communities (county_fips);

-- Federal disaster declarations (for county risk context)
CREATE TABLE IF NOT EXISTS fema.disaster_declarations (
    disaster_number     INT NOT NULL,
    declaration_type    TEXT,                    -- DR, EM, FM
    state               TEXT NOT NULL,
    county_fips         TEXT,
    county_area_name    TEXT,
    incident_type       TEXT,                    -- Flood, Hurricane, Earthquake, Fire, etc.
    declaration_title   TEXT,
    incident_begin_date DATE,
    incident_end_date   DATE,
    declaration_date    DATE,
    close_out_date      DATE,
    ih_program_declared BOOLEAN DEFAULT FALSE,   -- Individual and Households
    ia_program_declared BOOLEAN DEFAULT FALSE,   -- Individual Assistance
    pa_program_declared BOOLEAN DEFAULT FALSE,   -- Public Assistance
    total_ia_amount     NUMERIC(15,2),
    total_pa_amount     NUMERIC(15,2),
    source_id           UUID REFERENCES governance.sources(source_id),
    fetched_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (disaster_number, county_fips)
);

CREATE INDEX IF NOT EXISTS disaster_county_fips_idx ON fema.disaster_declarations (county_fips);
CREATE INDEX IF NOT EXISTS disaster_incident_type_idx ON fema.disaster_declarations (incident_type);
CREATE INDEX IF NOT EXISTS disaster_date_idx ON fema.disaster_declarations (declaration_date);

-- NFIP policy statistics by zip code
CREATE TABLE IF NOT EXISTS fema.nfip_policy_stats (
    zip_code            TEXT NOT NULL,
    county_fips         TEXT,
    report_year         INT NOT NULL,
    policies_in_force   INT,
    written_premium     NUMERIC(15,2),
    avg_premium         NUMERIC(9,2),
    buildings_insured   INT,
    contents_insured    INT,
    sfha_policies       INT,                     -- policies inside SFHA
    non_sfha_policies   INT,
    rr20_policies       INT,                     -- policies on RR2.0 methodology
    fetched_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (zip_code, report_year)
);

-- Source registration for FEMA disaster declarations
INSERT INTO governance.sources (
    short_name, display_name, agency, access_url,
    license_type, citation_template, requires_disclaimer, disclaimer_text
) VALUES (
    'fema_disasters',
    'FEMA Disaster Declarations Summary',
    'Federal Emergency Management Agency',
    'https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries',
    'CC0',
    'FEMA Disaster Declarations Summary, OpenFEMA API v2, accessed {access_date}. This product uses the Federal Emergency Management Agency''s OpenFEMA API, but is not endorsed by FEMA.',
    TRUE,
    'This product uses the Federal Emergency Management Agency''s OpenFEMA API, but is not endorsed by FEMA. The Federal Government or FEMA cannot vouch for the data or analyses derived from these data after the data have been retrieved from the Agency''s website(s).'
) ON CONFLICT (short_name) DO NOTHING;

INSERT INTO governance.sources (
    short_name, display_name, agency, access_url,
    license_type, citation_template, requires_disclaimer, disclaimer_text
) VALUES (
    'fema_nfip_stats',
    'NFIP Policy Statistics',
    'Federal Emergency Management Agency',
    'https://www.fema.gov/api/open/v2/FimaNfipPolicies',
    'CC0',
    'FEMA NFIP Policy Statistics, OpenFEMA API v2, accessed {access_date}.',
    TRUE,
    'This product uses the Federal Emergency Management Agency''s OpenFEMA API, but is not endorsed by FEMA.'
) ON CONFLICT (short_name) DO NOTHING;

-- ── 4. P&C Evaluation schema ────────────────────────────────
CREATE SCHEMA IF NOT EXISTS eval;

CREATE TABLE IF NOT EXISTS eval.pc_benchmark_questions (
    question_id         TEXT PRIMARY KEY,        -- e.g. pc_001
    category            TEXT NOT NULL,           -- coverage_types, exclusions, deductibles, claims, nfip_vs_private
    subcategory         TEXT,
    difficulty          TEXT CHECK (difficulty IN ('easy','medium','hard')),
    question            TEXT NOT NULL,
    reference_answer    TEXT NOT NULL,           -- gold-standard answer
    key_facts           TEXT[],                  -- specific facts that must appear
    wrong_answers       TEXT[],                  -- common misconceptions to penalise
    source_doc          TEXT,                    -- which corpus document this tests
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval.pc_benchmark_runs (
    run_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model               TEXT NOT NULL,
    num_questions       INT,
    avg_score           NUMERIC(5,3),
    category_scores     JSONB,                   -- {category: avg_score}
    metadata            JSONB
);

CREATE TABLE IF NOT EXISTS eval.pc_benchmark_results (
    result_id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id              UUID REFERENCES eval.pc_benchmark_runs(run_id),
    question_id         TEXT REFERENCES eval.pc_benchmark_questions(question_id),
    model_answer        TEXT,
    score               NUMERIC(4,3),            -- 0.000 – 1.000
    key_facts_found     TEXT[],
    key_facts_missing   TEXT[],
    wrong_answers_triggered TEXT[],
    judge_reasoning     TEXT,
    latency_ms          INT,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);