"""
NOAA Storm Events Pipeline
Natural Hazards Insurance Advisor — Phase 1

Source: NOAA NCEI Storm Events Database
URL:    https://www.ncei.noaa.gov/stormevents/
Files:  Annual CSV bulk download (details, fatalities, locations)
        https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/

COMPLIANCE NOTES:
  - Values may be UNVERIFIED — cite this in all outputs
  - Typical publishing lag: 75-90 days after month end
  - Access timestamp required in citations

Usage:
    python noaa_storm_events_pipeline.py --db-dsn "postgresql://..." --year 2023
    python noaa_storm_events_pipeline.py --db-dsn "postgresql://..." --start-year 2010 --end-year 2023
"""

import argparse
import csv
import gzip
import io
import logging
import re
from datetime import datetime, timezone
from typing import Iterator

import psycopg2.extras
import requests

from base_pipeline import BasePipeline, PipelineError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

NOAA_STORM_BASE = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles"

# Damage string parser: "10.00K" -> 10000.0, "2.50M" -> 2500000.0
def parse_damage(s: str | None) -> float | None:
    if not s or s.strip() in ("", "0"):
        return 0.0
    s = s.strip().upper()
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    for suffix, mult in multipliers.items():
        if s.endswith(suffix):
            try:
                return float(s[:-1]) * mult
            except ValueError:
                return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_datetime_noaa(date_str: str | None, time_str: str | None) -> datetime | None:
    """Parse NOAA's BEGIN_DATE_TIME or separate date+time fields."""
    if not date_str:
        return None
    try:
        # NOAA format: "01-JAN-2023 12:30:00"
        combined = f"{date_str} {time_str or '00:00:00'}"
        return datetime.strptime(combined, "%d-%b-%Y %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class NOAAStormEventsPipeline(BasePipeline):
    VERSION = "0.1.0"
    SOURCE_SHORT_NAME = "noaa_storm_events"

    def __init__(self, db_dsn: str, years: list[int]):
        super().__init__(db_dsn)
        self.years = years

    def _get_file_url(self, year: int) -> str | None:
        """Find the exact filename for a given year from NOAA's index."""
        index_url = f"{NOAA_STORM_BASE}/"
        try:
            resp = requests.get(index_url, timeout=30)
            resp.raise_for_status()
            # NOAA directory listing wraps filenames in angle brackets: <filename>
            # e.g. <StormEvents_details-ftp_v1.0_d2023_c20250520.csv.gz>
            pattern = rf'StormEvents_details-ftp_v1\.0_d{year}_c\d+\.csv\.gz'
            matches = re.findall(pattern, resp.text)
            if matches:
                filename = sorted(matches)[-1]  # latest version
                logger.info(f"Found NOAA file: {filename}")
                return f"{NOAA_STORM_BASE}/{filename}"
        except Exception as e:
            logger.warning(f"Could not find NOAA file for {year}: {e}")
        return None

    def fetch(self) -> Iterator[list[dict]]:
        """Download and yield annual Storm Events CSV files."""
        for year in self.years:
            url = self._get_file_url(year)
            if not url:
                logger.warning(f"No NOAA Storm Events file found for year {year} — skipping")
                continue

            logger.info(f"Downloading NOAA Storm Events {year}: {url}")

            def do_download(u=url):
                resp = requests.get(u, timeout=120, stream=True)
                resp.raise_for_status()
                return resp.content

            try:
                gz_content = self._retry(do_download)
                with gzip.open(io.BytesIO(gz_content), "rt", encoding="utf-8", errors="replace") as f:
                    reader = csv.DictReader(f)
                    batch = []
                    for row in reader:
                        batch.append(dict(row))
                        if len(batch) >= 500:
                            yield batch
                            batch = []
                    if batch:
                        yield batch
                logger.info(f"NOAA Storm Events {year}: download complete")
            except Exception as e:
                logger.error(f"Failed to fetch NOAA {year}: {e}")
                continue

    def transform(self, raw: dict) -> dict | None:
        """Map NOAA CSV columns → DB schema."""
        event_id_str = raw.get("EVENT_ID", "").strip()
        if not event_id_str:
            return None
        try:
            event_id = int(event_id_str)
        except ValueError:
            return None

        year_str = raw.get("YEAR", "").strip()
        try:
            year = int(year_str)
        except ValueError:
            return None

        begin_dt = parse_datetime_noaa(raw.get("BEGIN_DATE_TIME"), None)
        end_dt = parse_datetime_noaa(raw.get("END_DATE_TIME"), None)

        if begin_dt:
            self._data_dates.append(begin_dt)

        # Parse lat/lon (may be empty for many events)
        def safe_coord(v: str | None) -> float | None:
            try:
                f = float(v) if v and v.strip() else None
                return f if f != 0.0 else None  # 0,0 is invalid
            except (ValueError, TypeError):
                return None

        begin_lat = safe_coord(raw.get("BEGIN_LAT"))
        begin_lon = safe_coord(raw.get("BEGIN_LON"))
        end_lat = safe_coord(raw.get("END_LAT"))
        end_lon = safe_coord(raw.get("END_LON"))

        def safe_int(v: str | None) -> int | None:
            try:
                return int(float(v)) if v and v.strip() else None
            except (ValueError, TypeError):
                return None

        def safe_float(v: str | None) -> float | None:
            try:
                return float(v) if v and v.strip() else None
            except (ValueError, TypeError):
                return None

        # County FIPS: combine STATE_FIPS (2 digits) + CZ_FIPS (3 digits)
        state_fips = raw.get("STATE_FIPS", "").strip().zfill(2)
        cz_fips = raw.get("CZ_FIPS", "").strip()
        cz_type = raw.get("CZ_TYPE", "").strip()
        county_fips = None
        if cz_type == "C" and state_fips and cz_fips:
            try:
                county_fips = f"{state_fips}{cz_fips.zfill(3)}"
            except Exception:
                pass

        return {
            "event_id": event_id,
            "episode_id": safe_int(raw.get("EPISODE_ID")),
            "state": raw.get("STATE", "").strip() or None,
            "state_fips": state_fips or None,
            "county_fips": county_fips,
            "cz_type": cz_type[:1] or None,
            "cz_name": raw.get("CZ_NAME", "").strip() or None,
            "event_type": raw.get("EVENT_TYPE", "").strip() or "Unknown",
            "begin_datetime": begin_dt,
            "end_datetime": end_dt,
            "year": year,
            "month_name": raw.get("MONTH_NAME", "").strip() or None,
            "begin_lat": begin_lat,
            "begin_lon": begin_lon,
            "end_lat": end_lat,
            "end_lon": end_lon,
            "injuries_direct": safe_int(raw.get("INJURIES_DIRECT")) or 0,
            "injuries_indirect": safe_int(raw.get("INJURIES_INDIRECT")) or 0,
            "deaths_direct": safe_int(raw.get("DEATHS_DIRECT")) or 0,
            "deaths_indirect": safe_int(raw.get("DEATHS_INDIRECT")) or 0,
            "damage_property": parse_damage(raw.get("DAMAGE_PROPERTY")),
            "damage_crops": parse_damage(raw.get("DAMAGE_CROPS")),
            "magnitude": safe_float(raw.get("MAGNITUDE")),
            "magnitude_type": raw.get("MAGNITUDE_TYPE", "").strip() or None,
            "fujita_scale": raw.get("TOR_F_SCALE", "").strip() or None,
            "tor_length": safe_float(raw.get("TOR_LENGTH")),
            "tor_width": safe_float(raw.get("TOR_WIDTH")),
            "event_narrative": (raw.get("EVENT_NARRATIVE") or "").strip() or None,
            "episode_narrative": (raw.get("EPISODE_NARRATIVE") or "").strip() or None,
            "source": raw.get("SOURCE", "").strip() or None,
            "wfo": raw.get("WFO", "").strip() or None,
        }

    def upsert_batch(self, conn, batch: list[dict]):
        cur = conn.cursor()
        insert_count = 0
        update_count = 0

        for record in batch:
            # Build geometry expressions for PostGIS
            geom_begin_sql = None
            geom_end_sql = None

            try:
                cur.execute("""
                    INSERT INTO hazard.storm_events (
                        event_id, episode_id, state, state_fips, county_fips,
                        cz_type, cz_name, event_type, begin_datetime, end_datetime,
                        year, month_name, begin_lat, begin_lon, end_lat, end_lon,
                        geom_begin, geom_end,
                        injuries_direct, injuries_indirect, deaths_direct, deaths_indirect,
                        damage_property, damage_crops, magnitude, magnitude_type,
                        fujita_scale, tor_length, tor_width,
                        event_narrative, episode_narrative, source, wfo,
                        source_id, run_id, access_timestamp, raw_record
                    ) VALUES (
                        %(event_id)s, %(episode_id)s, %(state)s, %(state_fips)s, %(county_fips)s,
                        %(cz_type)s, %(cz_name)s, %(event_type)s, %(begin_datetime)s, %(end_datetime)s,
                        %(year)s, %(month_name)s, %(begin_lat)s, %(begin_lon)s, %(end_lat)s, %(end_lon)s,
                        CASE WHEN %(begin_lat)s IS NOT NULL AND %(begin_lon)s IS NOT NULL
                             THEN ST_SetSRID(ST_MakePoint(%(begin_lon)s, %(begin_lat)s), 4326)
                             ELSE NULL END,
                        CASE WHEN %(end_lat)s IS NOT NULL AND %(end_lon)s IS NOT NULL
                             THEN ST_SetSRID(ST_MakePoint(%(end_lon)s, %(end_lat)s), 4326)
                             ELSE NULL END,
                        %(injuries_direct)s, %(injuries_indirect)s,
                        %(deaths_direct)s, %(deaths_indirect)s,
                        %(damage_property)s, %(damage_crops)s, %(magnitude)s, %(magnitude_type)s,
                        %(fujita_scale)s, %(tor_length)s, %(tor_width)s,
                        %(event_narrative)s, %(episode_narrative)s, %(source)s, %(wfo)s,
                        %(source_id)s, %(run_id)s, %(access_timestamp)s, %(raw_record)s
                    )
                    ON CONFLICT (event_id) DO UPDATE SET
                        damage_property = EXCLUDED.damage_property,
                        damage_crops = EXCLUDED.damage_crops,
                        deaths_direct = EXCLUDED.deaths_direct,
                        deaths_indirect = EXCLUDED.deaths_indirect,
                        run_id = EXCLUDED.run_id,
                        access_timestamp = EXCLUDED.access_timestamp
                """, record)

                if cur.rowcount == 1:
                    insert_count += 1
                else:
                    update_count += 1

            except Exception as e:
                logger.warning(f"Upsert error event_id={record.get('event_id')}: {e}")
                self._records_rejected += 1

        self._records_inserted += insert_count
        self._records_updated += update_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest NOAA Storm Events")
    parser.add_argument("--db-dsn", required=True)
    parser.add_argument("--year", type=int, help="Single year to ingest")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=datetime.now().year)
    parser.add_argument("--skip-if-fresh", action="store_true")
    args = parser.parse_args()

    years = [args.year] if args.year else list(range(args.start_year, args.end_year + 1))

    pipeline = NOAAStormEventsPipeline(db_dsn=args.db_dsn, years=years)

    if args.skip_if_fresh:
        freshness = pipeline.check_freshness()
        if freshness["status"] == "ok":
            logger.info(f"Skipping — last run {freshness['age_hours']}h ago")
            exit(0)
        logger.info(
            f"Note: NOAA Storm Events has ~88-day publishing lag. "
            "Recent months may be incomplete."
        )

    pipeline.run()