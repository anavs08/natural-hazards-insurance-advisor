-- ============================================================
-- Natural Hazards Insurance Advisor — Phase 1 Database Schema
-- PostgreSQL 15+ with PostGIS 3.x
-- ============================================================

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Schema namespaces
CREATE SCHEMA IF NOT EXISTS hazard;      -- raw hazard event data
CREATE SCHEMA IF NOT EXISTS nfip;        -- FEMA / NFIP data
CREATE SCHEMA IF NOT EXISTS audit;       -- evidence packets + immutable logs
CREATE SCHEMA IF NOT EXISTS governance;  -- provenance, source registry, disclaimers

-- ============================================================
-- GOVERNANCE: SOURCE REGISTRY
-- Every ingested dataset must be registered here.
-- ============================================================
CREATE TABLE governance.sources (
    source_id                   UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    short_name                  TEXT NOT NULL UNIQUE,
    display_name                TEXT NOT NULL,
    agency                      TEXT NOT NULL,
    base_url                    TEXT NOT NULL,
    terms_url                   TEXT,
    citation_template           TEXT NOT NULL,
    requires_access_timestamp   BOOLEAN NOT NULL DEFAULT TRUE,
    not_endorsed_disclaimer     TEXT,
    known_lag_days              INTEGER,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO governance.sources
    (short_name, display_name, agency, base_url, terms_url, citation_template,
     requires_access_timestamp, not_endorsed_disclaimer, known_lag_days)
VALUES
(
    'openfema_nfip_claims',
    'OpenFEMA NFIP Redacted Claims Dataset',
    'FEMA',
    'https://www.fema.gov/openfema-data-page/fima-nfip-redacted-claims-v2',
    'https://www.fema.gov/about/openfema/terms-conditions',
    'Data retrieved from OpenFEMA NFIP Redacted Claims (accessed {access_datetime}). '
    'This analysis is not endorsed by FEMA. FEMA cannot vouch for the data or analyses '
    'derived from these data after retrieval.',
    TRUE,
    'This analysis is not endorsed by FEMA. FEMA cannot vouch for the data or '
    'analyses derived from these data after retrieval.',
    NULL
),
(
    'noaa_storm_events',
    'NOAA Storm Events Database',
    'NOAA',
    'https://www.ncei.noaa.gov/stormevents/',
    'https://www.ncei.noaa.gov/stormevents/faq.jsp',
    'NOAA National Centers for Environmental Information, Storm Events Database '
    '(accessed {access_datetime}). Values may be unverified; use with caution. '
    'Typical publishing lag: 75-90 days after month end.',
    TRUE,
    'NOAA Storm Events values may be unverified. Users are cautioned to use this data carefully.',
    88
),
(
    'usgs_earthquake_catalog',
    'USGS ComCat Earthquake Catalog',
    'USGS',
    'https://earthquake.usgs.gov/fdsnws/event/1/',
    'https://earthquake.usgs.gov/data/comcat/',
    'U.S. Geological Survey, Earthquake Hazards Program, ComCat Earthquake Catalog '
    '(accessed {access_datetime}).',
    TRUE,
    NULL,
    NULL
);

-- ============================================================
-- GOVERNANCE: INGESTION RUNS
-- ============================================================
CREATE TABLE governance.ingestion_runs (
    run_id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    source_id           UUID NOT NULL REFERENCES governance.sources(source_id),
    pipeline_version    TEXT NOT NULL,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at        TIMESTAMPTZ,
    status              TEXT NOT NULL DEFAULT 'running'
                            CHECK (status IN ('running','success','failed','partial')),
    records_inserted    INTEGER,
    records_updated     INTEGER,
    records_rejected    INTEGER,
    data_date_min       DATE,
    data_date_max       DATE,
    access_url          TEXT,
    access_timestamp    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    checksum_sha256     TEXT,
    error_message       TEXT,
    metadata            JSONB
);

CREATE INDEX ON governance.ingestion_runs(source_id);
CREATE INDEX ON governance.ingestion_runs(started_at DESC);
CREATE INDEX ON governance.ingestion_runs(status);

-- ============================================================
-- NFIP: FLOOD CLAIMS
-- ============================================================
CREATE TABLE nfip.flood_claims (
    id                                      BIGSERIAL PRIMARY KEY,
    claim_id                                TEXT UNIQUE,
    date_of_loss                            DATE,
    year_of_loss                            INTEGER GENERATED ALWAYS AS (EXTRACT(YEAR FROM date_of_loss)::INTEGER) STORED,
    state                                   CHAR(2),
    county_fips                             CHAR(5),
    community_id                            TEXT,
    flood_zone                              TEXT,
    census_tract                            TEXT,
    geom                                    GEOMETRY(Point, 4326),
    amount_paid_on_building_claim           NUMERIC(14,2),
    amount_paid_on_contents_claim           NUMERIC(14,2),
    amount_paid_on_icc_claim                NUMERIC(14,2),
    total_amount_paid                       NUMERIC(14,2)
        GENERATED ALWAYS AS (
            COALESCE(amount_paid_on_building_claim, 0)
            + COALESCE(amount_paid_on_contents_claim, 0)
            + COALESCE(amount_paid_on_icc_claim, 0)
        ) STORED,
    total_building_insurance_coverage       NUMERIC(14,2),
    total_contents_insurance_coverage       NUMERIC(14,2),
    occupancy_type                          TEXT,
    building_description                    TEXT,
    base_flood_elevation                    NUMERIC(6,2),
    lowest_floor_elevation                  NUMERIC(6,2),
    post_firm_construction_indicator        BOOLEAN,
    primary_residence_indicator             BOOLEAN,
    reported_zip_code                       TEXT,
    -- Provenance (REQUIRED - OpenFEMA compliance)
    source_id                               UUID NOT NULL REFERENCES governance.sources(source_id),
    run_id                                  UUID NOT NULL REFERENCES governance.ingestion_runs(run_id),
    access_timestamp                        TIMESTAMPTZ NOT NULL,
    raw_record                              JSONB,
    ingested_at                             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX ON nfip.flood_claims(date_of_loss);
CREATE INDEX ON nfip.flood_claims(year_of_loss);
CREATE INDEX ON nfip.flood_claims(state);
CREATE INDEX ON nfip.flood_claims(county_fips);
CREATE INDEX ON nfip.flood_claims(flood_zone);
CREATE INDEX ON nfip.flood_claims USING GIST(geom) WHERE geom IS NOT NULL;

-- ============================================================
-- HAZARD: NOAA STORM EVENTS
-- NOTE: Values may be unverified; 75-90 day publishing lag
-- ============================================================
CREATE TABLE hazard.storm_events (
    id                  BIGSERIAL PRIMARY KEY,
    event_id            BIGINT UNIQUE NOT NULL,
    episode_id          BIGINT,
    state               TEXT,
    state_fips          CHAR(2),
    county_fips         CHAR(5),
    cz_type             CHAR(1),
    cz_name             TEXT,
    event_type          TEXT NOT NULL,
    begin_datetime      TIMESTAMPTZ,
    end_datetime        TIMESTAMPTZ,
    year                INTEGER NOT NULL,
    month_name          TEXT,
    begin_lat           NUMERIC(8,4),
    begin_lon           NUMERIC(8,4),
    end_lat             NUMERIC(8,4),
    end_lon             NUMERIC(8,4),
    geom_begin          GEOMETRY(Point, 4326),
    geom_end            GEOMETRY(Point, 4326),
    geom_track          GEOMETRY(LineString, 4326),
    injuries_direct     INTEGER DEFAULT 0,
    injuries_indirect   INTEGER DEFAULT 0,
    deaths_direct       INTEGER DEFAULT 0,
    deaths_indirect     INTEGER DEFAULT 0,
    damage_property     NUMERIC(16,2),
    damage_crops        NUMERIC(16,2),
    magnitude           NUMERIC(6,2),
    magnitude_type      TEXT,
    fujita_scale        TEXT,
    tor_length          NUMERIC(8,2),
    tor_width           NUMERIC(8,2),
    event_narrative     TEXT,
    episode_narrative   TEXT,
    source              TEXT,
    wfo                 TEXT,
    -- Provenance (REQUIRED - NOAA compliance)
    source_id           UUID NOT NULL REFERENCES governance.sources(source_id),
    run_id              UUID NOT NULL REFERENCES governance.ingestion_runs(run_id),
    access_timestamp    TIMESTAMPTZ NOT NULL,
    data_vintage_note   TEXT DEFAULT 'NOAA Storm Events values may be unverified. Typical publishing lag 75-90 days after month end.',
    raw_record          JSONB,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX ON hazard.storm_events(event_type);
CREATE INDEX ON hazard.storm_events(year);
CREATE INDEX ON hazard.storm_events(begin_datetime);
CREATE INDEX ON hazard.storm_events(state_fips);
CREATE INDEX ON hazard.storm_events(county_fips);
CREATE INDEX ON hazard.storm_events USING GIST(geom_begin) WHERE geom_begin IS NOT NULL;
CREATE INDEX ON hazard.storm_events USING GIST(geom_track) WHERE geom_track IS NOT NULL;

-- ============================================================
-- HAZARD: USGS EARTHQUAKE EVENTS
-- ============================================================
CREATE TABLE hazard.earthquake_events (
    id              BIGSERIAL PRIMARY KEY,
    usgs_id         TEXT UNIQUE NOT NULL,
    event_time      TIMESTAMPTZ NOT NULL,
    updated_time    TIMESTAMPTZ,
    latitude        NUMERIC(9,5) NOT NULL,
    longitude       NUMERIC(9,5) NOT NULL,
    depth_km        NUMERIC(7,3),
    geom            GEOMETRY(Point, 4326)
                    GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)) STORED,
    mag             NUMERIC(4,2),
    mag_type        TEXT,
    mag_error       NUMERIC(4,2),
    horizontal_error    NUMERIC(8,3),
    depth_error         NUMERIC(8,3),
    rms                 NUMERIC(6,3),
    gap                 NUMERIC(6,2),
    nst                 INTEGER,
    event_type          TEXT DEFAULT 'earthquake',
    status              TEXT,
    net                 TEXT,
    location_source     TEXT,
    place               TEXT,
    felt                INTEGER,
    cdi                 NUMERIC(3,1),
    mmi                 NUMERIC(3,1),
    alert               TEXT,
    tsunami             BOOLEAN DEFAULT FALSE,
    sig                 INTEGER,
    -- Provenance (REQUIRED)
    source_id           UUID NOT NULL REFERENCES governance.sources(source_id),
    run_id              UUID NOT NULL REFERENCES governance.ingestion_runs(run_id),
    access_timestamp    TIMESTAMPTZ NOT NULL,
    raw_record          JSONB,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX ON hazard.earthquake_events(event_time);
CREATE INDEX ON hazard.earthquake_events(mag);
CREATE INDEX ON hazard.earthquake_events(status);
CREATE INDEX ON hazard.earthquake_events USING GIST(geom);
CREATE INDEX earthquake_geom_mag_idx ON hazard.earthquake_events USING GIST(geom) WHERE mag >= 3.0;

-- ============================================================
-- AUDIT: EVIDENCE PACKETS
-- Every advisor response must generate one.
-- Aligns with NIST AI RMF + GenAI profile.
-- ============================================================
CREATE TABLE audit.evidence_packets (
    packet_id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id          UUID NOT NULL,
    request_id          UUID NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    query_type          TEXT NOT NULL,
    query_parameters    JSONB NOT NULL,
    tool_trace          JSONB NOT NULL DEFAULT '[]',
    sources_cited       JSONB NOT NULL DEFAULT '[]',
    confidence_level    TEXT CHECK (confidence_level IN ('high','medium','low','escalate')),
    uncertainty_note    TEXT,
    escalation_reason   TEXT,
    response_summary    TEXT,
    output_hash_sha256  TEXT,
    oldest_data_date    DATE,
    newest_data_date    DATE,
    freshness_warning   TEXT,
    injection_signal    BOOLEAN DEFAULT FALSE,
    injection_note      TEXT,
    blocked_tool_attempts JSONB DEFAULT '[]',
    tenant_id           TEXT
);

CREATE INDEX ON audit.evidence_packets(session_id);
CREATE INDEX ON audit.evidence_packets(created_at DESC);
CREATE INDEX ON audit.evidence_packets(query_type);
CREATE INDEX ON audit.evidence_packets(confidence_level);
CREATE INDEX ON audit.evidence_packets(injection_signal) WHERE injection_signal = TRUE;

-- ============================================================
-- AUDIT: TOOL GATEWAY ACCESS LOG (IMMUTABLE)
-- ============================================================
CREATE TABLE audit.tool_gateway_log (
    log_id          BIGSERIAL PRIMARY KEY,
    logged_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    packet_id       UUID REFERENCES audit.evidence_packets(packet_id),
    session_id      UUID NOT NULL,
    request_id      UUID NOT NULL,
    tool_name       TEXT NOT NULL,
    tool_allowed    BOOLEAN NOT NULL,
    deny_reason     TEXT,
    input_payload   JSONB,
    output_summary  JSONB,
    duration_ms     INTEGER,
    schema_valid    BOOLEAN,
    authz_passed    BOOLEAN,
    rate_limit_hit  BOOLEAN DEFAULT FALSE,
    injection_flag  BOOLEAN DEFAULT FALSE
);

-- Immutability rules
CREATE RULE tool_gateway_log_no_update AS ON UPDATE TO audit.tool_gateway_log DO INSTEAD NOTHING;
CREATE RULE tool_gateway_log_no_delete AS ON DELETE TO audit.tool_gateway_log DO INSTEAD NOTHING;

CREATE INDEX ON audit.tool_gateway_log(session_id);
CREATE INDEX ON audit.tool_gateway_log(logged_at DESC);
CREATE INDEX ON audit.tool_gateway_log(tool_name);
CREATE INDEX ON audit.tool_gateway_log(tool_allowed) WHERE tool_allowed = FALSE;
CREATE INDEX ON audit.tool_gateway_log(injection_flag) WHERE injection_flag = TRUE;

-- ============================================================
-- CONVENIENCE VIEWS
-- ============================================================
CREATE VIEW governance.source_freshness AS
SELECT
    s.short_name,
    s.agency,
    s.known_lag_days,
    r.completed_at                          AS last_successful_ingest,
    NOW() - r.completed_at                  AS age,
    r.data_date_max                         AS latest_event_date,
    CASE
        WHEN r.completed_at IS NULL              THEN 'never_ingested'
        WHEN NOW() - r.completed_at > INTERVAL '7 days' THEN 'stale'
        ELSE 'ok'
    END                                     AS freshness_status
FROM governance.sources s
LEFT JOIN LATERAL (
    SELECT * FROM governance.ingestion_runs ir
    WHERE ir.source_id = s.source_id AND ir.status = 'success'
    ORDER BY ir.completed_at DESC LIMIT 1
) r ON TRUE;

CREATE VIEW hazard.storm_event_county_summary AS
SELECT
    county_fips, state_fips, event_type,
    COUNT(*)                                AS event_count,
    MIN(begin_datetime)::DATE               AS earliest_event,
    MAX(begin_datetime)::DATE               AS latest_event,
    ROUND(COUNT(*) / NULLIF(
        EXTRACT(YEAR FROM MAX(begin_datetime))
        - EXTRACT(YEAR FROM MIN(begin_datetime)) + 1, 0), 2) AS avg_events_per_year,
    SUM(COALESCE(damage_property, 0))       AS total_property_damage,
    SUM(COALESCE(deaths_direct,0) + COALESCE(deaths_indirect,0)) AS total_deaths
FROM hazard.storm_events
WHERE county_fips IS NOT NULL
GROUP BY county_fips, state_fips, event_type;

CREATE VIEW hazard.earthquake_grid_summary AS
SELECT
    ROUND(latitude::NUMERIC, 1)     AS lat_bin,
    ROUND(longitude::NUMERIC, 1)    AS lon_bin,
    COUNT(*)                        AS total_events,
    COUNT(*) FILTER (WHERE mag >= 3.0)  AS events_m3_plus,
    COUNT(*) FILTER (WHERE mag >= 5.0)  AS events_m5_plus,
    COUNT(*) FILTER (WHERE mag >= 6.0)  AS events_m6_plus,
    MAX(mag)                        AS max_magnitude,
    MIN(event_time)::DATE           AS first_event_date,
    MAX(event_time)::DATE           AS last_event_date
FROM hazard.earthquake_events
WHERE status != 'deleted'
GROUP BY lat_bin, lon_bin;

-- ============================================================
-- ROLES (Principle of Least Privilege)
-- The LLM/advisor service is READ-ONLY.
-- Only pipeline_writer role can INSERT/UPDATE hazard data.
-- ============================================================
DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'advisor_readonly')
    THEN CREATE ROLE advisor_readonly; END IF; END $$;

GRANT USAGE ON SCHEMA hazard, nfip, audit, governance TO advisor_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA hazard TO advisor_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA nfip TO advisor_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA governance TO advisor_readonly;
GRANT SELECT, INSERT ON audit.evidence_packets TO advisor_readonly;
GRANT SELECT, INSERT ON audit.tool_gateway_log TO advisor_readonly;
GRANT USAGE ON SEQUENCE audit.tool_gateway_log_log_id_seq TO advisor_readonly;

DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'pipeline_writer')
    THEN CREATE ROLE pipeline_writer; END IF; END $$;

GRANT USAGE ON SCHEMA hazard, nfip, audit, governance TO pipeline_writer;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA hazard TO pipeline_writer;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA nfip TO pipeline_writer;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA governance TO pipeline_writer;
GRANT SELECT, INSERT ON audit.tool_gateway_log TO pipeline_writer;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA hazard TO pipeline_writer;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA nfip TO pipeline_writer;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA governance TO pipeline_writer;
-- CRITICAL: Pipeline cannot write evidence packets (advisor only)
GRANT SELECT ON audit.evidence_packets TO pipeline_writer;