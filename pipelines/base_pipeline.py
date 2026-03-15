"""
Base Pipeline
Natural Hazards Insurance Advisor — Phase 1

Shared infrastructure for all ingestion pipelines:
- Provenance tracking (ingestion_runs table)
- Evidence packet metadata generation
- Retry logic with exponential backoff
- Schema validation
- Freshness checks
"""

import hashlib
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    pass


class BasePipeline(ABC):
    """
    Abstract base for all ingestion pipelines.
    Subclasses implement fetch() and transform().
    """

    VERSION = "0.1.0"          # override in subclass
    SOURCE_SHORT_NAME = ""     # override in subclass (must match governance.sources)

    def __init__(self, db_dsn: str):
        self.db_dsn = db_dsn
        self._source_id: str | None = None
        self._run_id: str | None = None
        self._records_inserted = 0
        self._records_updated = 0
        self._records_rejected = 0
        self._data_dates: list[datetime] = []
        self.access_timestamp = datetime.now(timezone.utc)

    # --------------------------------------------------------
    # Database helpers
    # --------------------------------------------------------
    @contextmanager
    def _get_conn(self) -> Iterator[psycopg2.extensions.connection]:
        conn = psycopg2.connect(self.db_dsn, cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _resolve_source_id(self) -> str:
        """Look up source_id from governance.sources by short_name."""
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT source_id FROM governance.sources WHERE short_name = %s",
                (self.SOURCE_SHORT_NAME,)
            )
            row = cur.fetchone()
            if not row:
                raise PipelineError(
                    f"Source '{self.SOURCE_SHORT_NAME}' not found in governance.sources. "
                    "Run 001_schema.sql first."
                )
            return str(row["source_id"])

    # --------------------------------------------------------
    # Run lifecycle
    # --------------------------------------------------------
    def _start_run(self, access_url: str | None = None) -> str:
        run_id = str(uuid.uuid4())
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO governance.ingestion_runs
                    (run_id, source_id, pipeline_version, access_url, access_timestamp)
                VALUES (%s, %s, %s, %s, %s)
            """, (run_id, self._source_id, self.VERSION, access_url, self.access_timestamp))
        self._run_id = run_id
        logger.info(f"[{self.SOURCE_SHORT_NAME}] Run started: {run_id}")
        return run_id

    def _complete_run(self, status: str = "success", error: str | None = None):
        data_min = min(self._data_dates).date() if self._data_dates else None
        data_max = max(self._data_dates).date() if self._data_dates else None
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                UPDATE governance.ingestion_runs SET
                    completed_at = NOW(),
                    status = %s,
                    records_inserted = %s,
                    records_updated = %s,
                    records_rejected = %s,
                    data_date_min = %s,
                    data_date_max = %s,
                    error_message = %s
                WHERE run_id = %s
            """, (
                status,
                self._records_inserted, self._records_updated, self._records_rejected,
                data_min, data_max,
                error, self._run_id
            ))
        logger.info(
            f"[{self.SOURCE_SHORT_NAME}] Run {self._run_id} {status}: "
            f"+{self._records_inserted} inserted, ~{self._records_updated} updated, "
            f"✗{self._records_rejected} rejected"
        )

    # --------------------------------------------------------
    # Retry helper
    # --------------------------------------------------------
    @staticmethod
    def _retry(fn, max_attempts: int = 3, base_delay: float = 2.0):
        """Exponential backoff retry for HTTP calls."""
        last_err = None
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as e:
                last_err = e
                if attempt < max_attempts - 1:
                    wait = base_delay * (2 ** attempt)
                    logger.warning(f"Attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
                    time.sleep(wait)
        raise PipelineError(f"All {max_attempts} attempts failed. Last error: {last_err}")

    # --------------------------------------------------------
    # Freshness check
    # --------------------------------------------------------
    def check_freshness(self) -> dict:
        """Check if this source needs re-ingestion based on last successful run."""
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                SELECT completed_at, data_date_max
                FROM governance.ingestion_runs
                WHERE source_id = %s AND status = 'success'
                ORDER BY completed_at DESC LIMIT 1
            """, (self._source_id,))
            row = cur.fetchone()
        if not row:
            return {"status": "never_ingested", "last_run": None, "data_date_max": None}
        age_hours = (datetime.now(timezone.utc) - row["completed_at"]).total_seconds() / 3600
        return {
            "status": "ok" if age_hours < 168 else "stale",  # stale after 7 days
            "last_run": row["completed_at"].isoformat(),
            "data_date_max": row["data_date_max"].isoformat() if row["data_date_max"] else None,
            "age_hours": round(age_hours, 1),
        }

    # --------------------------------------------------------
    # Checksum
    # --------------------------------------------------------
    @staticmethod
    def _checksum(data: Any) -> str:
        raw = json.dumps(data, sort_keys=True, default=str).encode()
        return hashlib.sha256(raw).hexdigest()

    # --------------------------------------------------------
    # Abstract interface
    # --------------------------------------------------------
    @abstractmethod
    def fetch(self) -> Iterator[list[dict]]:
        """Yield batches of raw records from the upstream source."""

    @abstractmethod
    def transform(self, raw: dict) -> dict | None:
        """Transform one raw record into a DB-ready dict. Return None to reject."""

    @abstractmethod
    def upsert_batch(self, conn, batch: list[dict]):
        """Insert/update a batch of transformed records."""

    # --------------------------------------------------------
    # Run orchestration
    # --------------------------------------------------------
    def run(self, access_url: str | None = None, batch_size: int = 500):
        self._source_id = self._resolve_source_id()
        self._start_run(access_url)

        try:
            with self._get_conn() as conn:
                for raw_batch in self.fetch():
                    transformed = []
                    for raw in raw_batch:
                        try:
                            record = self.transform(raw)
                            if record is not None:
                                record["source_id"] = self._source_id
                                record["run_id"] = self._run_id
                                record["access_timestamp"] = self.access_timestamp
                                record["raw_record"] = json.dumps(raw)
                                transformed.append(record)
                                if hasattr(record, "get") and record.get("event_date"):
                                    self._data_dates.append(record["event_date"])
                            else:
                                self._records_rejected += 1
                        except Exception as e:
                            logger.warning(f"Transform error (skipping record): {e}")
                            self._records_rejected += 1

                    if transformed:
                        self.upsert_batch(conn, transformed)
                        conn.commit()

            self._complete_run("success")

        except Exception as e:
            self._complete_run("failed", error=str(e))
            raise