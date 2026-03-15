"""
Celery Worker Configuration
Natural Hazards Insurance Advisor — Phase 2

Parallel pipeline execution with Redis broker.
Handles: USGS + NOAA + OpenFEMA simultaneous ingestion.

Setup:
    brew install redis
    brew services start redis
    celery -A celery_worker worker --loglevel=info --concurrency=3
"""

import json
import logging
import os
import sys

# Ensure project root and pipelines dir are on the path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(PROJECT_ROOT, "pipelines")
for p in [PROJECT_ROOT, PIPELINES_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Top-level imports — must happen before Celery forks workers
from pipelines.usgs_earthquake_pipeline import USGSEarthquakePipeline
from pipelines.noaa_storm_events_pipeline import NOAAStormEventsPipeline
from pipelines.openfema_nfip_pipeline import OpenFemaNFIPPipeline
from datetime import datetime, timezone

from celery import Celery, group, chord
from celery.utils.log import get_task_logger

# ============================================================
# CELERY APP CONFIGURATION
# ============================================================
app = Celery("hazard_advisor")

app.conf.update(
    broker_url=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    result_backend=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),

    # Serialization
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # Timeouts — pipelines can take a while
    task_soft_time_limit=3600,   # 1 hour soft limit
    task_time_limit=7200,        # 2 hour hard limit

    # Retry policy
    task_acks_late=True,         # only ack after task completes
    task_reject_on_worker_lost=True,

    # Progress tracking via Redis
    task_track_started=True,
    result_expires=86400,        # keep results 24 hours

    # Worker settings
    worker_prefetch_multiplier=1,  # one task at a time per worker
    worker_max_tasks_per_child=10, # restart worker after 10 tasks (memory safety)
)

logger = get_task_logger(__name__)

DB_DSN = os.environ.get(
    "DB_DSN",
    "postgresql://postgres:postgres@localhost/hazard_advisor"
)


# ============================================================
# PROGRESS REPORTER
# Stores progress in Redis so the dashboard can poll it.
# ============================================================
def _report_progress(task, stage: str, pct: int, detail: str = ""):
    """Update task progress state in Redis."""
    task.update_state(
        state="PROGRESS",
        meta={
            "stage": stage,
            "percent": pct,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


# ============================================================
# PIPELINE TASKS
# ============================================================

@app.task(bind=True, name="pipelines.usgs_earthquake", max_retries=2)
def run_usgs_pipeline(
    self,
    start_date: str = None,
    end_date: str = None,
    days: int = 30,
    min_mag: float = 2.5,
    min_lat: float = 24.0,
    max_lat: float = 50.0,
    min_lon: float = -125.0,
    max_lon: float = -66.0,
):
    """Celery task: ingest USGS earthquake catalog."""
    from datetime import timedelta
    _report_progress(self, "starting", 0, "Initializing USGS pipeline")

    try:
        now = datetime.now(timezone.utc)
        if start_date and end_date:
            sd = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
            ed = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
        else:
            sd = now - timedelta(days=days)
            ed = now

        _report_progress(self, "fetching", 10,
                         f"Fetching M{min_mag}+ events {sd.date()}→{ed.date()}")

        pipeline = USGSEarthquakePipeline(
            db_dsn=DB_DSN,
            start_date=sd,
            end_date=ed,
            min_magnitude=min_mag,
            min_lat=min_lat, max_lat=max_lat,
            min_lon=min_lon, max_lon=max_lon,
        )

        # Monkey-patch to report progress during run
        original_upsert = pipeline.upsert_batch
        def upsert_with_progress(conn, batch):
            original_upsert(conn, batch)
            inserted = pipeline._records_inserted + pipeline._records_updated
            _report_progress(self, "inserting", min(80, 10 + inserted // 10),
                           f"{inserted} events processed")
        pipeline.upsert_batch = upsert_with_progress

        pipeline.run()
        _report_progress(self, "complete", 100,
                        f"{pipeline._records_inserted} inserted, "
                        f"{pipeline._records_updated} updated, "
                        f"{pipeline._records_rejected} rejected")

        return {
            "status": "success",
            "source": "usgs_earthquake_catalog",
            "inserted": pipeline._records_inserted,
            "updated": pipeline._records_updated,
            "rejected": pipeline._records_rejected,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as e:
        logger.error(f"USGS pipeline failed: {e}")
        raise self.retry(exc=e, countdown=60)


@app.task(bind=True, name="pipelines.noaa_storm_events", max_retries=2)
def run_noaa_pipeline(self, start_year: int = 2020, end_year: int = None):
    """Celery task: ingest NOAA Storm Events."""
    end_year = end_year or datetime.now().year
    years = list(range(start_year, end_year + 1))

    _report_progress(self, "starting", 0,
                    f"Initializing NOAA pipeline for {start_year}–{end_year}")

    try:
        pipeline = NOAAStormEventsPipeline(db_dsn=DB_DSN, years=years)

        total_years = len(years)
        completed_years = [0]  # mutable for closure

        original_fetch = pipeline.fetch
        def fetch_with_progress():
            for i, batch in enumerate(original_fetch()):
                # Estimate progress based on years processed
                pct = min(90, int((completed_years[0] / total_years) * 80) + 10)
                _report_progress(self, "fetching", pct,
                               f"Processing year batch ({pipeline._records_inserted} inserted so far)")
                yield batch

        pipeline.fetch = fetch_with_progress
        pipeline.run()

        _report_progress(self, "complete", 100,
                        f"{pipeline._records_inserted} inserted, "
                        f"{pipeline._records_rejected} rejected")

        return {
            "status": "success",
            "source": "noaa_storm_events",
            "years": years,
            "inserted": pipeline._records_inserted,
            "updated": pipeline._records_updated,
            "rejected": pipeline._records_rejected,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as e:
        logger.error(f"NOAA pipeline failed: {e}")
        raise self.retry(exc=e, countdown=60)


@app.task(bind=True, name="pipelines.openfema_nfip", max_retries=2)
def run_openfema_pipeline(self, start_year: int = 2020, end_year: int = None):
    """Celery task: ingest OpenFEMA NFIP claims."""
    end_year = end_year or datetime.now().year
    _report_progress(self, "starting", 0,
                    f"Initializing OpenFEMA pipeline for {start_year}–{end_year}")

    try:
        pipeline = OpenFemaNFIPPipeline(
            db_dsn=DB_DSN,
            start_year=start_year,
            end_year=end_year,
        )

        original_upsert = pipeline.upsert_batch
        def upsert_with_progress(conn, batch):
            original_upsert(conn, batch)
            total = pipeline._records_inserted + pipeline._records_updated
            pct = min(90, 10 + total // 2000)
            _report_progress(self, "inserting", pct,
                           f"{total:,} claims processed")
        pipeline.upsert_batch = upsert_with_progress

        pipeline.run()
        _report_progress(self, "complete", 100,
                        f"{pipeline._records_inserted:,} inserted, "
                        f"{pipeline._records_rejected} rejected")

        return {
            "status": "success",
            "source": "openfema_nfip_claims",
            "inserted": pipeline._records_inserted,
            "updated": pipeline._records_updated,
            "rejected": pipeline._records_rejected,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as e:
        logger.error(f"OpenFEMA pipeline failed: {e}")
        raise self.retry(exc=e, countdown=60)


# ============================================================
# ORCHESTRATION TASK
# Fires all three pipelines in parallel and collects results.
# ============================================================
@app.task(bind=True, name="pipelines.run_all")
def run_all_pipelines(
    self,
    usgs_days: int = 30,
    noaa_start_year: int = 2020,
    fema_start_year: int = 2020,
    usgs_min_mag: float = 2.5,
):
    """
    Launch all three pipelines in parallel using a Celery group.
    Results are collected once all complete.
    """
    _report_progress(self, "dispatching", 5, "Launching parallel pipeline workers")

    job = group(
        run_usgs_pipeline.s(days=usgs_days, min_mag=usgs_min_mag),
        run_noaa_pipeline.s(start_year=noaa_start_year),
        run_openfema_pipeline.s(start_year=fema_start_year),
    )

    result = job.apply_async()
    _report_progress(self, "running", 10,
                    f"3 workers running in parallel (group id: {result.id})")

    # Wait for all to complete
    results = result.get(timeout=7200, propagate=False)

    summary = {
        "status": "complete",
        "pipelines": results,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "total_inserted": sum(
            r.get("inserted", 0) for r in results if isinstance(r, dict)
        ),
    }
    _report_progress(self, "complete", 100,
                    f"All pipelines complete. "
                    f"Total inserted: {summary['total_inserted']:,}")
    return summary