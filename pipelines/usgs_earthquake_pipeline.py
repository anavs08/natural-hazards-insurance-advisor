"""
USGS Earthquake Catalog Pipeline
Natural Hazards Insurance Advisor — Phase 1

Source: USGS ComCat / FDSN Event Web Service
API:    https://earthquake.usgs.gov/fdsnws/event/1/
Docs:   https://earthquake.usgs.gov/data/comcat/

NOTES:
  - USGS recommends real-time feeds for performance-critical use cases
  - For bulk historical ingest, use the API with date windows
  - Access timestamp required in citations

Usage:
    # Recent 30 days, M2.5+ globally
    python usgs_earthquake_pipeline.py --db-dsn "postgresql://..." --days 30 --min-mag 2.5

    # Historical range
    python usgs_earthquake_pipeline.py --db-dsn "postgresql://..." \\
        --start-date 2020-01-01 --end-date 2023-12-31 --min-mag 2.5
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone
from typing import Iterator

import psycopg2.extras
import requests

from base_pipeline import BasePipeline, PipelineError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

USGS_FDSN_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
USGS_MAX_RESULTS = 20000  # USGS hard limit per request


class USGSEarthquakePipeline(BasePipeline):
    VERSION = "0.1.0"
    SOURCE_SHORT_NAME = "usgs_earthquake_catalog"

    def __init__(
        self,
        db_dsn: str,
        start_date: datetime,
        end_date: datetime,
        min_magnitude: float = 2.5,
        max_magnitude: float | None = None,
        min_depth: float | None = None,
        max_depth: float | None = None,
        # Bounding box (optional — None = global)
        min_lat: float | None = None,
        max_lat: float | None = None,
        min_lon: float | None = None,
        max_lon: float | None = None,
    ):
        super().__init__(db_dsn)
        self.start_date = start_date
        self.end_date = end_date
        self.min_magnitude = min_magnitude
        self.max_magnitude = max_magnitude
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.min_lat = min_lat
        self.max_lat = max_lat
        self.min_lon = min_lon
        self.max_lon = max_lon

    def fetch(self) -> Iterator[list[dict]]:
        """
        Paginate USGS FDSN API in 30-day windows to stay under 20k record limit.
        Returns GeoJSON features.
        """
        window_start = self.start_date
        window_days = 30

        while window_start < self.end_date:
            window_end = min(window_start + timedelta(days=window_days), self.end_date)

            params = {
                "format": "geojson",
                "starttime": window_start.strftime("%Y-%m-%dT%H:%M:%S"),
                "endtime": window_end.strftime("%Y-%m-%dT%H:%M:%S"),
                "minmagnitude": self.min_magnitude,
                "orderby": "time-asc",
                "limit": USGS_MAX_RESULTS,
            }
            if self.max_magnitude:
                params["maxmagnitude"] = self.max_magnitude
            if self.min_depth is not None:
                params["mindepth"] = self.min_depth
            if self.max_depth is not None:
                params["maxdepth"] = self.max_depth
            if self.min_lat is not None:
                params.update({
                    "minlatitude": self.min_lat, "maxlatitude": self.max_lat,
                    "minlongitude": self.min_lon, "maxlongitude": self.max_lon,
                })

            logger.info(
                f"USGS: fetching {window_start.date()} → {window_end.date()} "
                f"(M{self.min_magnitude}+)"
            )

            def do_request(p=params):
                resp = requests.get(USGS_FDSN_URL, params=p, timeout=60)
                resp.raise_for_status()
                return resp.json()

            try:
                data = self._retry(do_request)
                features = data.get("features", [])
                total = data.get("metadata", {}).get("count", len(features))
                logger.info(
                    f"USGS: {len(features)} events "
                    f"{window_start.date()}→{window_end.date()} "
                    f"(API count: {total})"
                )
                if total >= USGS_MAX_RESULTS:
                    logger.warning(
                        f"Hit USGS limit ({USGS_MAX_RESULTS}) for window "
                        f"{window_start.date()}→{window_end.date()}. "
                        "Consider narrowing the window or bounding box."
                    )

                if features:
                    yield features

            except Exception as e:
                logger.error(
                    f"USGS fetch error for {window_start.date()}→{window_end.date()}: {e}"
                )

            window_start = window_end

    def transform(self, raw: dict) -> dict | None:
        """Map USGS GeoJSON feature → DB schema."""
        props = raw.get("properties", {})
        geometry = raw.get("geometry", {})
        coords = geometry.get("coordinates", [])

        usgs_id = raw.get("id", "").strip()
        if not usgs_id:
            return None

        if len(coords) < 2:
            return None

        lon, lat = float(coords[0]), float(coords[1])
        depth_km = float(coords[2]) if len(coords) > 2 else None

        # USGS time is epoch milliseconds
        ts_ms = props.get("time")
        updated_ms = props.get("updated")
        event_time = None
        updated_time = None
        if ts_ms:
            event_time = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            self._data_dates.append(event_time)
        if updated_ms:
            updated_time = datetime.fromtimestamp(updated_ms / 1000, tz=timezone.utc)

        def safe_float(v):
            try:
                return float(v) if v is not None else None
            except (ValueError, TypeError):
                return None

        def safe_int(v):
            try:
                return int(v) if v is not None else None
            except (ValueError, TypeError):
                return None

        return {
            "usgs_id": usgs_id,
            "event_time": event_time,
            "updated_time": updated_time,
            "latitude": lat,
            "longitude": lon,
            "depth_km": depth_km,
            "mag": safe_float(props.get("mag")),
            "mag_type": props.get("magType"),
            "mag_error": safe_float(props.get("magError")),
            "horizontal_error": safe_float(props.get("horizontalError")),
            "depth_error": safe_float(props.get("depthError")),
            "rms": safe_float(props.get("rms")),
            "gap": safe_float(props.get("gap")),
            "nst": safe_int(props.get("nst")),
            "event_type": props.get("type", "earthquake"),
            "status": props.get("status"),
            "net": props.get("net"),
            "location_source": props.get("locationSource"),
            "mag_source": props.get("magSource"),
            "place": props.get("place"),
            "felt": safe_int(props.get("felt")),
            "cdi": safe_float(props.get("cdi")),
            "mmi": safe_float(props.get("mmi")),
            "alert": props.get("alert"),
            "tsunami": bool(props.get("tsunami", 0)),
            "sig": safe_int(props.get("sig")),
            "ids": props.get("ids"),
        }

    def upsert_batch(self, conn, batch: list[dict]):
        cur = conn.cursor()
        insert_count = 0
        update_count = 0

        for record in batch:
            try:
                cur.execute("""
                    INSERT INTO hazard.earthquake_events (
                        usgs_id, event_time, updated_time, latitude, longitude, depth_km,
                        mag, mag_type, mag_error, horizontal_error, depth_error, rms, gap, nst,
                        event_type, status, net, location_source, mag_source, place,
                        felt, cdi, mmi, alert, tsunami, sig, ids,
                        source_id, run_id, access_timestamp, raw_record
                    ) VALUES (
                        %(usgs_id)s, %(event_time)s, %(updated_time)s,
                        %(latitude)s, %(longitude)s, %(depth_km)s,
                        %(mag)s, %(mag_type)s, %(mag_error)s,
                        %(horizontal_error)s, %(depth_error)s, %(rms)s, %(gap)s, %(nst)s,
                        %(event_type)s, %(status)s, %(net)s, %(location_source)s,
                        %(mag_source)s, %(place)s,
                        %(felt)s, %(cdi)s, %(mmi)s, %(alert)s, %(tsunami)s, %(sig)s, %(ids)s,
                        %(source_id)s, %(run_id)s, %(access_timestamp)s, %(raw_record)s
                    )
                    ON CONFLICT (usgs_id) DO UPDATE SET
                        updated_time = EXCLUDED.updated_time,
                        mag = EXCLUDED.mag,
                        status = EXCLUDED.status,
                        felt = EXCLUDED.felt,
                        cdi = EXCLUDED.cdi,
                        mmi = EXCLUDED.mmi,
                        alert = EXCLUDED.alert,
                        sig = EXCLUDED.sig,
                        run_id = EXCLUDED.run_id,
                        access_timestamp = EXCLUDED.access_timestamp
                """, record)

                if cur.rowcount == 1:
                    insert_count += 1
                else:
                    update_count += 1

            except Exception as e:
                logger.warning(f"Upsert error usgs_id={record.get('usgs_id')}: {e}")
                self._records_rejected += 1

        self._records_inserted += insert_count
        self._records_updated += update_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest USGS Earthquake Catalog")
    parser.add_argument("--db-dsn", required=True)
    parser.add_argument("--days", type=int, help="Ingest last N days (overrides start/end-date)")
    parser.add_argument("--start-date", default="2000-01-01")
    parser.add_argument("--end-date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--min-mag", type=float, default=2.5)
    parser.add_argument("--max-mag", type=float)
    # CONUS bounding box (default: United States)
    parser.add_argument("--min-lat", type=float, default=24.0)
    parser.add_argument("--max-lat", type=float, default=50.0)
    parser.add_argument("--min-lon", type=float, default=-125.0)
    parser.add_argument("--max-lon", type=float, default=-66.0)
    parser.add_argument("--global", dest="global_bbox", action="store_true",
                        help="Fetch globally (ignores lat/lon bounds)")
    parser.add_argument("--skip-if-fresh", action="store_true")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    if args.days:
        start_date = now - timedelta(days=args.days)
        end_date = now
    else:
        start_date = datetime.strptime(args.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_date = datetime.strptime(args.end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    pipeline = USGSEarthquakePipeline(
        db_dsn=args.db_dsn,
        start_date=start_date,
        end_date=end_date,
        min_magnitude=args.min_mag,
        max_magnitude=args.max_mag,
        min_lat=None if args.global_bbox else args.min_lat,
        max_lat=None if args.global_bbox else args.max_lat,
        min_lon=None if args.global_bbox else args.min_lon,
        max_lon=None if args.global_bbox else args.max_lon,
    )

    if args.skip_if_fresh:
        freshness = pipeline.check_freshness()
        if freshness["status"] == "ok":
            logger.info(f"Skipping — last run {freshness['age_hours']}h ago")
            exit(0)

    pipeline.run()