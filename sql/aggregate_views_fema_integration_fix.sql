-- ============================================================
-- Migration 003 — Phase 9 FIX (corrected for actual schema)
-- ============================================================

-- ── 1. county_flood_stats — composite key ──────────────────
DROP MATERIALIZED VIEW IF EXISTS nfip.county_flood_percentiles CASCADE;
DROP MATERIALIZED VIEW IF EXISTS nfip.county_flood_stats CASCADE;

CREATE MATERIALIZED VIEW nfip.county_flood_stats AS
SELECT
    f.county_fips,
    f.state,
    COUNT(*)                                                        AS total_claims,
    COUNT(DISTINCT f.year_of_loss)                                  AS years_with_claims,
    MIN(f.year_of_loss)                                             AS first_claim_year,
    MAX(f.year_of_loss)                                             AS last_claim_year,
    ROUND(COUNT(*) / NULLIF(COUNT(DISTINCT f.year_of_loss),0)::NUMERIC, 2)
                                                                    AS avg_claims_per_year,
    ROUND(AVG(f.amount_paid_on_building_claim +
              COALESCE(f.amount_paid_on_contents_claim, 0)), 2)     AS avg_total_payout,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (
        ORDER BY f.amount_paid_on_building_claim +
                 COALESCE(f.amount_paid_on_contents_claim, 0)
    )::NUMERIC, 2)                                                  AS median_total_payout,
    ROUND(MAX(f.amount_paid_on_building_claim +
              COALESCE(f.amount_paid_on_contents_claim, 0)), 2)     AS max_single_claim,
    SUM(f.amount_paid_on_building_claim +
        COALESCE(f.amount_paid_on_contents_claim, 0))               AS total_loss_dollars,
    ROUND(SUM(
        CASE
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 1  THEN 1.0
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 3  THEN 0.85
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 5  THEN 0.70
            WHEN f.year_of_loss >= EXTRACT(YEAR FROM NOW()) - 10 THEN 0.50
            ELSE 0.30
        END
    )::NUMERIC, 2)                                                  AS recency_weighted_claims
FROM nfip.flood_claims f
GROUP BY f.county_fips, f.state;

CREATE UNIQUE INDEX county_flood_stats_fips_state_idx
    ON nfip.county_flood_stats (county_fips, state);
CREATE INDEX county_flood_stats_fips_idx
    ON nfip.county_flood_stats (county_fips);

-- ── 1b. Percentile view ─────────────────────────────────────
CREATE MATERIALIZED VIEW nfip.county_flood_percentiles AS
SELECT
    county_fips, state,
    avg_claims_per_year, median_total_payout, recency_weighted_claims,
    ROUND(PERCENT_RANK() OVER (ORDER BY avg_claims_per_year)     * 100)::INT AS freq_percentile,
    ROUND(PERCENT_RANK() OVER (ORDER BY median_total_payout)     * 100)::INT AS severity_percentile,
    ROUND(PERCENT_RANK() OVER (ORDER BY recency_weighted_claims) * 100)::INT AS composite_percentile
FROM nfip.county_flood_stats;

CREATE UNIQUE INDEX county_flood_pct_fips_state_idx
    ON nfip.county_flood_percentiles (county_fips, state);
CREATE INDEX county_flood_pct_fips_idx
    ON nfip.county_flood_percentiles (county_fips);

-- ── 2. county_eq_stats — lat/lon grid fallback ─────────────
-- earthquake_events has no county_fips; aggregate by 0.5-degree grid cell
DROP MATERIALIZED VIEW IF EXISTS hazard.county_eq_stats CASCADE;

CREATE MATERIALIZED VIEW hazard.county_eq_stats AS
SELECT
    ROUND(latitude::NUMERIC, 1)::TEXT || ',' ||
    ROUND(longitude::NUMERIC, 1)::TEXT                          AS county_fips,
    COUNT(*)                                                    AS total_events,
    COUNT(DISTINCT EXTRACT(YEAR FROM event_time))               AS years_with_events,
    ROUND(COUNT(*) / NULLIF(
        EXTRACT(YEAR FROM NOW()) - MIN(EXTRACT(YEAR FROM event_time)) + 1, 0
    )::NUMERIC, 3)                                              AS annual_freq,
    ROUND(MAX(mag)::NUMERIC, 2)                                 AS max_magnitude,
    ROUND(AVG(mag)::NUMERIC, 3)                                 AS avg_magnitude,
    ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP
        (ORDER BY mag)::NUMERIC, 2)                             AS p90_magnitude
FROM hazard.earthquake_events
WHERE latitude IS NOT NULL AND longitude IS NOT NULL
GROUP BY ROUND(latitude::NUMERIC, 1), ROUND(longitude::NUMERIC, 1);

CREATE INDEX county_eq_stats_fips_idx
    ON hazard.county_eq_stats (county_fips);

-- ── 3. county_storm_stats — correct column names ────────────
-- county_fips: direct column; begin_datetime (no underscore);
-- damage_property / damage_crops are TEXT so we skip them here
DROP MATERIALIZED VIEW IF EXISTS hazard.county_storm_stats CASCADE;

CREATE MATERIALIZED VIEW hazard.county_storm_stats AS
SELECT
    s.county_fips,
    s.event_type,
    COUNT(*)                                                    AS total_events,
    ROUND(COUNT(*) / NULLIF(
        EXTRACT(YEAR FROM NOW()) - MIN(EXTRACT(YEAR FROM s.begin_datetime)) + 1, 0
    )::NUMERIC, 3)                                              AS annual_freq,
    SUM(COALESCE(s.deaths_direct, 0) +
        COALESCE(s.deaths_indirect, 0))                         AS total_deaths
FROM hazard.storm_events s
WHERE s.county_fips IS NOT NULL
GROUP BY s.county_fips, s.event_type;

CREATE INDEX county_storm_stats_fips_idx
    ON hazard.county_storm_stats (county_fips);

-- ── 4. governance.sources — correct column names ────────────
-- Actual columns: base_url, not_endorsed_disclaimer
INSERT INTO governance.sources (
    short_name, display_name, agency, base_url,
    citation_template, requires_access_timestamp, not_endorsed_disclaimer
) VALUES (
    'fema_disasters',
    'FEMA Disaster Declarations Summary',
    'Federal Emergency Management Agency',
    'https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries',
    'FEMA Disaster Declarations Summary, OpenFEMA API v2, accessed {access_date}.',
    TRUE,
    'This product uses the Federal Emergency Management Agency''s OpenFEMA API, but is not endorsed by FEMA.'
) ON CONFLICT (short_name) DO NOTHING;

INSERT INTO governance.sources (
    short_name, display_name, agency, base_url,
    citation_template, requires_access_timestamp, not_endorsed_disclaimer
) VALUES (
    'fema_nfip_stats',
    'NFIP Policy Statistics',
    'Federal Emergency Management Agency',
    'https://www.fema.gov/api/open/v2/FimaNfipPolicies',
    'FEMA NFIP Policy Statistics, OpenFEMA API v2, accessed {access_date}.',
    TRUE,
    'This product uses the Federal Emergency Management Agency''s OpenFEMA API, but is not endorsed by FEMA.'
) ON CONFLICT (short_name) DO NOTHING;

-- ── VERIFY ────────────────────────────────────────────────
SELECT view_name, rows FROM (
    SELECT 'nfip.county_flood_stats'       AS view_name, COUNT(*) AS rows FROM nfip.county_flood_stats
    UNION ALL
    SELECT 'nfip.county_flood_percentiles',               COUNT(*) FROM nfip.county_flood_percentiles
    UNION ALL
    SELECT 'hazard.county_eq_stats',                      COUNT(*) FROM hazard.county_eq_stats
    UNION ALL
    SELECT 'hazard.county_storm_stats',                   COUNT(*) FROM hazard.county_storm_stats
) t
ORDER BY view_name;