"""
OpenFEMA NFIP Claims Pipeline
Natural Hazards Insurance Advisor — Phase 1

Source: OpenFEMA NFIP Redacted Claims v2
API:    https://www.fema.gov/openfema-data-page/fima-nfip-redacted-claims-v2

COMPLIANCE NOTES (OpenFEMA Terms of Service):
  - Must cite access date/time in all outputs
  - Must state "This analysis is not endorsed by FEMA"
  - Must note "FEMA cannot vouch for analyses after retrieval"
  - Must not use FEMA logos without authorization
  - No PII — dataset is already redacted, but we store no individual identifiers

Usage:
    python openfema_nfip_pipeline.py --db-dsn "postgresql://..." [--skip-if-fresh]
"""

import argparse
import json
import logging
from datetime import date, datetime, timezone
from typing import Iterator

import psycopg2.extras
import requests

from base_pipeline import BasePipeline, PipelineError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

OPENFEMA_BASE_URL = "https://www.fema.gov/api/open/v2/FimaNfipClaims"
PAGE_SIZE = 1000  # OpenFEMA max = 1000 per page


class OpenFemaNFIPPipeline(BasePipeline):
    VERSION = "0.1.0"
    SOURCE_SHORT_NAME = "openfema_nfip_claims"

    # Fields to request from OpenFEMA (reduces payload size)
    FIELDS = [
        "id", "dateOfLoss", "policyCount", "state", "countyCode",
        "communityId", "floodZone", "censusTract", "reportedZipCode",
        "amountPaidOnBuildingClaim", "amountPaidOnContentsClaim",
        "amountPaidOnIccClaim", "buildingDamageAmount", "contentsDamageAmount",
        "totalBuildingInsuranceCoverage", "totalContentsInsuranceCoverage",
        "occupancyType", "buildingDescription", "baseFloodElevation",
        "lowestFloorElevation", "numberOfFloorsInInsuredBuilding",
        "postFirmConstructionIndicator", "primaryResidenceIndicator",
        "agricultureStructureIndicator",
    ]

    def __init__(self, db_dsn: str, start_year: int | None = None, end_year: int | None = None):
        super().__init__(db_dsn)
        self.start_year = start_year or 1978  # NFIP began 1968; claims data from ~1978
        self.end_year = end_year or datetime.now().year

    def fetch(self) -> Iterator[list[dict]]:
        """
        Paginate through OpenFEMA NFIP Claims API.
        Note: $select omitted to avoid URL length limits — fields filtered in transform().
        """
        skip = 0
        total_fetched = 0

        while True:
            url = (
                f"{OPENFEMA_BASE_URL}"
                f"?$filter=yearOfLoss ge {self.start_year} and yearOfLoss le {self.end_year}"
                f"&$top={PAGE_SIZE}"
                f"&$skip={skip}"
                f"&$format=json"
            )
            logger.info(f"Fetching OpenFEMA NFIP: skip={skip}")

            def do_request():
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                return resp.json()

            data = self._retry(do_request)
            records = data.get("FimaNfipClaims", [])

            if not records:
                logger.info(f"OpenFEMA NFIP: no more records at skip={skip}")
                break

            total_fetched += len(records)
            metadata = data.get("metadata", {})
            logger.info(f"OpenFEMA NFIP: fetched {len(records)} records (total so far: {total_fetched}), metadata keys: {list(metadata.keys())}, metadata: {metadata}")
            yield records

            # OpenFEMA paginates — keep going until fewer than PAGE_SIZE records returned
            if len(records) < PAGE_SIZE:
                break  # last page

            skip += PAGE_SIZE

    def transform(self, raw: dict) -> dict | None:
        """Map OpenFEMA field names → DB column names."""
        date_of_loss_str = raw.get("dateOfLoss")
        if not date_of_loss_str:
            return None  # reject records without loss date

        try:
            date_of_loss = datetime.fromisoformat(date_of_loss_str[:10]).date()
        except (ValueError, TypeError):
            logger.debug(f"Unparseable dateOfLoss: {date_of_loss_str}")
            return None

        def safe_float(v):
            try:
                return float(v) if v is not None else None
            except (ValueError, TypeError):
                return None

        def safe_bool(v):
            if v is None:
                return None
            if isinstance(v, bool):
                return v
            return str(v).lower() in ("true", "1", "yes", "y")

        record = {
            "claim_id": str(raw.get("id")) if raw.get("id") else None,
            "date_of_loss": date_of_loss,
            "state": (raw.get("state") or "")[:2] or None,
            "county_fips": raw.get("countyCode"),
            "community_id": raw.get("communityId"),
            "flood_zone": raw.get("floodZone"),
            "census_tract": raw.get("censusTract"),
            "reported_zip_code": raw.get("reportedZipCode"),
            "amount_paid_on_building_claim": safe_float(raw.get("amountPaidOnBuildingClaim")),
            "amount_paid_on_contents_claim": safe_float(raw.get("amountPaidOnContentsClaim")),
            "amount_paid_on_icc_claim": safe_float(raw.get("amountPaidOnIccClaim")),
            "total_building_insurance_coverage": safe_float(raw.get("totalBuildingInsuranceCoverage")),
            "total_contents_insurance_coverage": safe_float(raw.get("totalContentsInsuranceCoverage")),
            "occupancy_type": raw.get("occupancyType"),
            "building_description": raw.get("buildingDescription"),
            "base_flood_elevation": safe_float(raw.get("baseFloodElevation")),
            "lowest_floor_elevation": safe_float(raw.get("lowestFloorElevation")),
            "post_firm_construction_indicator": safe_bool(raw.get("postFirmConstructionIndicator")),
            "primary_residence_indicator": safe_bool(raw.get("primaryResidenceIndicator")),
        }

        # Track data dates for run metadata
        self._data_dates.append(datetime.combine(date_of_loss, datetime.min.time()))

        return record

    def upsert_batch(self, conn, batch: list[dict]):
        """Bulk upsert using INSERT ON CONFLICT."""
        cur = conn.cursor()
        insert_count = 0
        update_count = 0

        for record in batch:
            try:
                cur.execute("""
                    INSERT INTO nfip.flood_claims (
                        claim_id, date_of_loss, state, county_fips, community_id,
                        flood_zone, census_tract, reported_zip_code,
                        amount_paid_on_building_claim, amount_paid_on_contents_claim,
                        amount_paid_on_icc_claim, total_building_insurance_coverage,
                        total_contents_insurance_coverage, occupancy_type,
                        building_description, base_flood_elevation, lowest_floor_elevation,
                        post_firm_construction_indicator, primary_residence_indicator,
                        source_id, run_id, access_timestamp, raw_record
                    ) VALUES (
                        %(claim_id)s, %(date_of_loss)s, %(state)s, %(county_fips)s,
                        %(community_id)s, %(flood_zone)s, %(census_tract)s,
                        %(reported_zip_code)s, %(amount_paid_on_building_claim)s,
                        %(amount_paid_on_contents_claim)s, %(amount_paid_on_icc_claim)s,
                        %(total_building_insurance_coverage)s,
                        %(total_contents_insurance_coverage)s, %(occupancy_type)s,
                        %(building_description)s, %(base_flood_elevation)s,
                        %(lowest_floor_elevation)s, %(post_firm_construction_indicator)s,
                        %(primary_residence_indicator)s,
                        %(source_id)s, %(run_id)s, %(access_timestamp)s, %(raw_record)s
                    )
                    ON CONFLICT (claim_id) DO UPDATE SET
                        amount_paid_on_building_claim = EXCLUDED.amount_paid_on_building_claim,
                        amount_paid_on_contents_claim = EXCLUDED.amount_paid_on_contents_claim,
                        amount_paid_on_icc_claim = EXCLUDED.amount_paid_on_icc_claim,
                        run_id = EXCLUDED.run_id,
                        access_timestamp = EXCLUDED.access_timestamp
                """, record)

                if cur.rowcount == 1:
                    insert_count += 1
                else:
                    update_count += 1
            except Exception as e:
                logger.warning(f"Upsert error for claim_id={record.get('claim_id')}: {e}")
                self._records_rejected += 1

        self._records_inserted += insert_count
        self._records_updated += update_count
        logger.debug(f"Batch: +{insert_count} inserted, ~{update_count} updated")


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest OpenFEMA NFIP Claims")
    parser.add_argument("--db-dsn", required=True, help="PostgreSQL DSN")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=datetime.now().year)
    parser.add_argument(
        "--skip-if-fresh",
        action="store_true",
        help="Skip if last successful run was within 7 days",
    )
    args = parser.parse_args()

    pipeline = OpenFemaNFIPPipeline(
        db_dsn=args.db_dsn,
        start_year=args.start_year,
        end_year=args.end_year,
    )

    if args.skip_if_fresh:
        freshness = pipeline.check_freshness()
        if freshness["status"] == "ok":
            logger.info(f"Skipping — last run was {freshness['age_hours']}h ago (within 7-day window)")
            exit(0)

    access_url = (
        f"{OPENFEMA_BASE_URL}?yearOfLoss={args.start_year}-{args.end_year}"
    )
    pipeline.run(access_url=access_url)