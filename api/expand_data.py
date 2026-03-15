"""
Historical Data Expansion — Phase 9
Natural Hazards Insurance Advisor

Extends all three data pipelines to full historical ranges:
  - OpenFEMA NFIP Claims: 1978–present (~2.3M records)
  - USGS Earthquake Catalog: 2000–present (~160K events, M2.5+)
  - NOAA Storm Events: 2000–present (~1.8M records)

Also refreshes the precomputed aggregate materialized views after ingestion.

Usage:
    # Expand all (takes 30-90 minutes total)
    python expand_data.py all --db-dsn "postgresql://postgres:postgres@localhost/hazard_advisor"

    # Individual pipelines
    python expand_data.py nfip --start-year 1978
    python expand_data.py usgs --start-year 2000 --min-mag 2.5
    python expand_data.py noaa --start-year 2000

    # Just refresh views (after manual pipeline runs)
    python expand_data.py refresh-views

    # Check current row counts
    python expand_data.py status
"""

import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")


# ── ROW COUNT / STATUS ───────────────────────────────────────
def print_status(db_dsn: str):
    """Print current row counts and data coverage for all tables."""
    queries = [
        ("nfip.flood_claims",
         "SELECT COUNT(*) AS rows, MIN(year_of_loss) AS first_year, MAX(year_of_loss) AS last_year FROM nfip.flood_claims"),
        ("hazard.earthquake_events",
         "SELECT COUNT(*) AS rows, MIN(event_time)::DATE AS first_date, MAX(event_time)::DATE AS last_date FROM hazard.earthquake_events"),
        ("hazard.storm_events",
         "SELECT COUNT(*) AS rows, MIN(begin_date_time)::DATE AS first_date, MAX(begin_date_time)::DATE AS last_date FROM hazard.storm_events"),
        ("nfip.county_flood_stats (materialized view)",
         "SELECT COUNT(*) AS rows FROM nfip.county_flood_stats"),
        ("hazard.county_eq_stats (materialized view)",
         "SELECT COUNT(*) AS rows FROM hazard.county_eq_stats"),
        ("hazard.county_storm_stats (materialized view)",
         "SELECT COUNT(*) AS rows FROM hazard.county_storm_stats"),
    ]

    print(f"\n{'=' * 70}")
    print(f"DATABASE STATUS — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'=' * 70}")

    try:
        conn = psycopg2.connect(db_dsn, cursor_factory=psycopg2.extras.RealDictCursor)
        cur = conn.cursor()
        for label, q in queries:
            try:
                cur.execute(q)
                row = cur.fetchone()
                if row:
                    parts = [f"{k}: {v}" for k, v in row.items()]
                    print(f"  {label:<45} {' | '.join(parts)}")
            except Exception as e:
                print(f"  {label:<45} ERROR: {e}")
        cur.close()
        conn.close()
    except Exception as e:
        print(f"  Connection failed: {e}")
    print()


# ── MATERIALIZED VIEW REFRESH ────────────────────────────────
MATERIALIZED_VIEWS = [
    "nfip.county_flood_stats",
    "nfip.county_flood_percentiles",
    "hazard.county_eq_stats",
    "hazard.county_storm_stats",
]


def refresh_materialized_views(db_dsn: str):
    """
    Refresh all precomputed aggregate views.
    Must be run after any pipeline ingest to keep risk scores current.
    Takes 2-5 minutes depending on data volume.
    """
    logger.info("Refreshing materialized views...")
    try:
        conn = psycopg2.connect(db_dsn)
        conn.autocommit = True
        cur = conn.cursor()
        for view in MATERIALIZED_VIEWS:
            logger.info(f"  REFRESH MATERIALIZED VIEW {view}...")
            t0 = time.time()
            cur.execute(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {view}")
            elapsed = time.time() - t0
            logger.info(f"  Done in {elapsed:.1f}s")
        cur.close()
        conn.close()
        logger.info("All materialized views refreshed.")
        return True
    except Exception as e:
        logger.error(f"View refresh failed: {e}")
        # CONCURRENTLY requires a unique index — fall back to non-concurrent
        try:
            conn = psycopg2.connect(db_dsn)
            conn.autocommit = True
            cur = conn.cursor()
            for view in MATERIALIZED_VIEWS:
                cur.execute(f"REFRESH MATERIALIZED VIEW {view}")
            cur.close()
            conn.close()
            logger.info("Views refreshed (non-concurrent fallback).")
            return True
        except Exception as e2:
            logger.error(f"Fallback refresh also failed: {e2}")
            return False


# ── PIPELINE RUNNERS ─────────────────────────────────────────
def run_nfip_expansion(db_dsn: str, start_year: int = 1978):
    """
    Expand NFIP claims to full history from start_year.
    The OpenFEMA paginated API is the only source — no bulk download available.
    Expected: ~45-90 minutes for full 1978-present (2.3M records).

    Runs the existing openfema_nfip_pipeline.py with extended year range.
    """
    logger.info(f"Starting NFIP expansion: {start_year} → present")
    logger.info("Estimated time: 45-90 minutes for full history")
    logger.info("Run this overnight or in a background terminal session.")

    # The existing pipeline handles pagination automatically
    cmd = [
        sys.executable,
        "api/openfema_nfip_pipeline.py",
        "--db-dsn", db_dsn,
        "--start-year", str(start_year),
        "--end-year", str(datetime.now().year),
    ]
    logger.info(f"Command: {' '.join(cmd)}")
    return cmd


def run_usgs_expansion(db_dsn: str, start_year: int = 2000,
                       min_mag: float = 2.5):
    """
    Expand USGS earthquake catalog to full history.
    USGS API handles up to 20,000 events per request; pipeline chunks by 30-day windows.
    Expected: ~15-30 minutes for 2000-present.
    """
    start_date = f"{start_year}-01-01"
    end_date = datetime.now().strftime("%Y-%m-%d")
    logger.info(f"Starting USGS expansion: {start_date} → {end_date} (M{min_mag}+)")
    logger.info("Estimated time: 15-30 minutes for 2000-present")

    cmd = [
        sys.executable,
        "api/usgs_earthquake_pipeline.py",
        "--db-dsn", db_dsn,
        "--start-date", start_date,
        "--end-date", end_date,
        "--min-mag", str(min_mag),
    ]
    logger.info(f"Command: {' '.join(cmd)}")
    return cmd


def run_noaa_expansion(db_dsn: str, start_year: int = 2000):
    """
    Expand NOAA Storm Events to full history.
    Each year is a separate ~50MB CSV file from NCEI FTP.
    Expected: ~20-40 minutes for 2000-present.
    """
    logger.info(f"Starting NOAA expansion: {start_year} → present")
    logger.info("Estimated time: 20-40 minutes for 2000-present")

    cmd = [
        sys.executable,
        "api/noaa_storm_events_pipeline.py",
        "--db-dsn", db_dsn,
        "--start-year", str(start_year),
    ]
    logger.info(f"Command: {' '.join(cmd)}")
    return cmd


# ── DATA QUALITY CHECKS ──────────────────────────────────────
def run_data_quality_checks(db_dsn: str) -> dict:
    """
    Run post-ingestion data quality checks.
    Returns a dict of check_name → (passed, details).
    """
    checks = {}
    try:
        conn = psycopg2.connect(db_dsn, cursor_factory=psycopg2.extras.RealDictCursor)
        cur = conn.cursor()

        # 1. NFIP: no future claims
        cur.execute("""
            SELECT COUNT(*) AS cnt FROM nfip.flood_claims
            WHERE year_of_loss > EXTRACT(YEAR FROM NOW())
        """)
        n = cur.fetchone()["cnt"]
        checks["nfip_no_future_claims"] = (n == 0, f"{n} future claims found")

        # 2. NFIP: coverage across years
        cur.execute("""
            SELECT MIN(year_of_loss) AS first, MAX(year_of_loss) AS last,
                   COUNT(DISTINCT year_of_loss) AS years
            FROM nfip.flood_claims
        """)
        row = cur.fetchone()
        checks["nfip_year_coverage"] = (
            row["years"] > 5,
            f"{row['first']}-{row['last']} ({row['years']} years)"
        )

        # 3. USGS: reasonable magnitude range
        cur.execute("""
            SELECT MIN(mag) AS min_mag, MAX(mag) AS max_mag,
                   AVG(mag) AS avg_mag
            FROM hazard.earthquake_events
            WHERE mag IS NOT NULL
        """)
        row = cur.fetchone()
        if row["min_mag"] is not None:
            checks["usgs_magnitude_range"] = (
                float(row["min_mag"]) >= 0 and float(row["max_mag"]) <= 10,
                f"min={row['min_mag']:.1f}, max={row['max_mag']:.1f}, avg={row['avg_mag']:.2f}"
            )

        # 4. NOAA: event type diversity
        cur.execute("""
            SELECT COUNT(DISTINCT event_type) AS types
            FROM hazard.storm_events
        """)
        row = cur.fetchone()
        checks["noaa_event_type_diversity"] = (
            row["types"] > 10,
            f"{row['types']} distinct event types"
        )

        # 5. Flood percentile view populated
        cur.execute("SELECT COUNT(*) AS cnt FROM nfip.county_flood_percentiles")
        n = cur.fetchone()["cnt"]
        checks["flood_percentile_view"] = (
            n > 100,
            f"{n} counties with percentile scores"
        )

        # 6. No orphaned NFIP claims (source_id must be set)
        cur.execute("""
            SELECT COUNT(*) AS cnt FROM nfip.flood_claims
            WHERE source_id IS NULL
        """)
        n = cur.fetchone()["cnt"]
        checks["nfip_source_ids"] = (
            n == 0,
            f"{n} claims missing source_id"
        )

        cur.close()
        conn.close()

    except Exception as e:
        checks["db_connection"] = (False, str(e))

    # Print results
    print(f"\n{'=' * 60}")
    print("DATA QUALITY CHECKS")
    print(f"{'=' * 60}")
    passed = 0
    for name, (ok, detail) in checks.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {name:<40} {detail}")
        if ok:
            passed += 1
    print(f"\n{passed}/{len(checks)} checks passed")
    return checks


# ── GENERATE EXPANSION RUNBOOK ───────────────────────────────
def print_runbook(db_dsn: str):
    """
    Print a step-by-step runbook for running all expansions.
    """
    print(f"""
{'=' * 70}
PHASE 9 DATA EXPANSION RUNBOOK
{'=' * 70}

PREREQUISITES:
  - Database is running and accessible
  - All three pipeline scripts are in hazard_advisor/api/
  - python-dotenv loaded (ANTHROPIC_API_KEY, DB_DSN set)

STEP 1 — Apply Phase 9 schema migration:
  psql "${{DB_DSN}}" -f sql/003_phase9_schema.sql

STEP 2 — Copy new files to api/:
  cp fema_api.py         api/fema_api.py
  cp pdf_extractor.py    api/pdf_extractor.py
  cp rr20.py             api/rr20.py
  cp pc_eval.py          api/pc_eval.py
  cp expand_data.py      api/expand_data.py

STEP 3 — Install new dependencies:
  pip install pdfplumber pytesseract anthropic requests psycopg2-binary

STEP 4 — Expand USGS (fastest, ~15-30 min):
  DB_DSN="{db_dsn}" python3 api/usgs_earthquake_pipeline.py \\
      --db-dsn "${{DB_DSN}}" \\
      --start-date 2000-01-01 \\
      --end-date $(date +%Y-%m-%d) \\
      --min-mag 2.5

STEP 5 — Expand NOAA (~20-40 min):
  DB_DSN="{db_dsn}" python3 api/noaa_storm_events_pipeline.py \\
      --db-dsn "${{DB_DSN}}" \\
      --start-year 2000

STEP 6 — Expand NFIP (~45-90 min, run overnight):
  DB_DSN="{db_dsn}" python3 api/openfema_nfip_pipeline.py \\
      --db-dsn "${{DB_DSN}}" \\
      --start-year 1978

STEP 7 — Refresh materialized views (after all pipelines complete):
  python3 api/expand_data.py refresh-views --db-dsn "${{DB_DSN}}"

STEP 8 — Run data quality checks:
  python3 api/expand_data.py quality-check --db-dsn "${{DB_DSN}}"

STEP 9 — Re-run RAG eval to confirm baseline still holds:
  DB_DSN="{db_dsn}" python3 api/rag_eval.py --output eval_phase9.json

STEP 10 — Run P&C benchmark:
  ANTHROPIC_API_KEY="sk-ant-..." \\
  python3 api/pc_eval.py evaluate --limit 20 --output pc_eval_sample.json

STEP 11 — Merge RR2.0 documents into rag_corpus.py:
  # In api/rag_corpus.py, add at the end of DOCUMENTS list:
  from rr20 import get_rr20_corpus_additions
  DOCUMENTS = DOCUMENTS + get_rr20_corpus_additions()
  # Then re-ingest:
  DB_DSN="{db_dsn}" python3 api/rag_service.py ingest

STEP 12 — Register FEMA integration source and test:
  python3 api/fema_api.py flood-zone --fips 22071
  python3 api/fema_api.py disasters --fips 22071 --years 20
  python3 api/fema_api.py crs --fips 22071

STEP 13 — Add fema_api tools to tool_gateway.py AllowedTool enum:
  flood_zone_lookup    → calls fema_api.get_flood_zone()
  crs_discount_lookup  → calls fema_api.get_crs_discount()
  disaster_history     → calls fema_api.get_disaster_history()

STEP 14 — Test the full stack:
  python3 run.py
  # Open http://localhost:5001/static/advisor.html
  # Test: "I'm buying a home in New Orleans zip 70115 — what's the flood zone?"
  # Test: "What are the flood zone issues for FIPS 22071?"
{'=' * 70}
""")


# ── CLI ──────────────────────────────────────────────────────
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Phase 9 data expansion")
    p.add_argument("--db-dsn", default=DB_DSN)
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("status", help="Show current row counts")

    rv = sub.add_parser("refresh-views", help="Refresh materialized views")

    qc = sub.add_parser("quality-check", help="Run data quality checks")

    rb = sub.add_parser("runbook", help="Print expansion runbook")

    ni = sub.add_parser("nfip", help="Print NFIP expansion command")
    ni.add_argument("--start-year", type=int, default=1978)

    us = sub.add_parser("usgs", help="Print USGS expansion command")
    us.add_argument("--start-year", type=int, default=2000)
    us.add_argument("--min-mag", type=float, default=2.5)

    no = sub.add_parser("noaa", help="Print NOAA expansion command")
    no.add_argument("--start-year", type=int, default=2000)

    al = sub.add_parser("all", help="Print all expansion commands in order")

    args = p.parse_args()
    db = args.db_dsn

    if args.cmd == "status":
        print_status(db)
    elif args.cmd == "refresh-views":
        refresh_materialized_views(db)
    elif args.cmd == "quality-check":
        run_data_quality_checks(db)
    elif args.cmd == "runbook":
        print_runbook(db)
    elif args.cmd == "nfip":
        cmd = run_nfip_expansion(db, args.start_year)
        print("Run this command:")
        print(" ".join(cmd))
    elif args.cmd == "usgs":
        cmd = run_usgs_expansion(db, args.start_year, args.min_mag)
        print("Run this command:")
        print(" ".join(cmd))
    elif args.cmd == "noaa":
        cmd = run_noaa_expansion(db, args.start_year)
        print("Run this command:")
        print(" ".join(cmd))
    elif args.cmd == "all":
        print_runbook(db)
    else:
        p.print_help()


if __name__ == "__main__":
    main()