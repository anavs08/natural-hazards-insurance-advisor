"""
FEMA API Integration
Natural Hazards Insurance Advisor — Phase 9

Connects to four FEMA OpenFEMA / Map Service Center endpoints:

  1. fema_flood_zone_lookup  — FIRM flood zone for a county FIPS
                               (was always 0.0 due to missing data — now fixed)
  2. fema_crs_lookup         — Community Rating System discount for a zip/community
  3. fema_disaster_history   — Federal disaster declarations for a county
  4. fema_nfip_stats         — NFIP policy count and avg premium for a zip

All results are cached in the fema.* tables (30-day TTL for flood zones,
7-day TTL for everything else) to avoid hammering the API on every query.

Usage (standalone):
    python fema_api.py flood-zone --fips 22071
    python fema_api.py crs --zip 70115
    python fema_api.py disasters --fips 22071 --years 20
    python fema_api.py nfip-stats --zip 70115
    python fema_api.py refresh-all --fips 22071 --zip 70115

Tool Gateway integration:
    from fema_api import FemaApiClient
    client = FemaApiClient(db_dsn=DB_DSN)
    result = client.get_flood_zone(county_fips="22071")
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import psycopg2
import psycopg2.extras
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")

# ── API BASES ────────────────────────────────────────────────
OPENFEMA_BASE = "https://www.fema.gov/api/open/v2"
MSC_BASE = "https://msc.fema.gov/arcgis/rest/services/NFHL/Risk_Rating_2"

# Flood zone descriptions
ZONE_DESCRIPTIONS = {
    "A":    "High-risk 1% annual flood (Special Flood Hazard Area, no BFE)",
    "AE":   "High-risk 1% annual flood (Special Flood Hazard Area, with BFE)",
    "AO":   "High-risk 1% annual flood — shallow sheet flow",
    "AH":   "High-risk 1% annual flood — shallow ponding",
    "AR":   "High-risk — area with temporarily reduced SFHA",
    "A99":  "High-risk — area protected by levee (under construction)",
    "V":    "Coastal high-risk 1% annual flood (no BFE)",
    "VE":   "Coastal high-risk 1% annual flood (with BFE)",
    "X":    "Moderate- to low-risk flood zone",
    "B":    "Moderate-risk flood zone (legacy designation)",
    "C":    "Low-risk flood zone (legacy designation)",
    "D":    "Undetermined flood risk",
}
SFHA_ZONES = {"A", "AE", "AO", "AH", "AR", "A99", "V", "VE"}

# CRS discount table (class → SFHA discount %)
CRS_SFHA_DISCOUNTS = {1: 45, 2: 40, 3: 35, 4: 30, 5: 25,
                       6: 20, 7: 15, 8: 10, 9: 5, 10: 0}
CRS_NON_SFHA_DISCOUNTS = {1: 10, 2: 10, 3: 10, 4: 10, 5: 10,
                            6: 10, 7: 5, 8: 5, 9: 5, 10: 0}


def _make_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(total=3, backoff_factor=0.5,
                    status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers["User-Agent"] = "NaturalHazardsAdvisor/1.0 (educational use)"
    return s


class FemaApiClient:
    def __init__(self, db_dsn: str = DB_DSN):
        self.db_dsn = db_dsn
        self._sess = _make_session()

    def _db(self):
        return psycopg2.connect(self.db_dsn, cursor_factory=psycopg2.extras.RealDictCursor)

    # ── 1. FLOOD ZONE LOOKUP ─────────────────────────────────
    def get_flood_zone(self, county_fips: str) -> dict:
        """
        Return dominant flood zone classification for a county FIPS.

        Checks cache first (30-day TTL). Falls back to OpenFEMA NFIP
        policy statistics which include flood zone breakdowns.
        """
        county_fips = county_fips.zfill(5)

        # Cache hit?
        cached = self._flood_zone_from_cache(county_fips)
        if cached:
            return cached

        # Fetch from OpenFEMA NFIP Policies endpoint (zone breakdown by county)
        logger.info(f"Fetching flood zone data for FIPS {county_fips}")
        try:
            result = self._fetch_flood_zone_from_openfema(county_fips)
            self._cache_flood_zones(county_fips, result)
            return result
        except Exception as e:
            logger.warning(f"Flood zone fetch failed: {e}")
            return self._flood_zone_fallback(county_fips)

    def _fetch_flood_zone_from_openfema(self, county_fips: str) -> dict:
        """Use NFIP claims data to infer dominant zone."""
        state_fips = county_fips[:2]
        url = (f"{OPENFEMA_BASE}/FimaNfipClaims"
               f"?$filter=countyCode eq '{county_fips}'"
               f"&$select=floodZone,amountPaidOnBuildingClaim"
               f"&$top=5000")
        resp = self._sess.get(url, timeout=30)
        resp.raise_for_status()
        claims = resp.json().get("FimaNfipClaims", [])

        zone_counts: dict[str, int] = {}
        zone_damage: dict[str, float] = {}
        for c in claims:
            z = (c.get("floodZone") or "").strip().upper()
            if z:
                zone_counts[z] = zone_counts.get(z, 0) + 1
                zone_damage[z] = (zone_damage.get(z, 0.0)
                                  + float(c.get("amountPaidOnBuildingClaim") or 0))

        if not zone_counts:
            return self._flood_zone_fallback(county_fips)

        # Dominant zone by claim count
        dominant = max(zone_counts, key=zone_counts.get)
        sfha = dominant in SFHA_ZONES
        zones_present = [
            {
                "zone": z,
                "claim_count": cnt,
                "total_damage": round(zone_damage.get(z, 0), 2),
                "is_sfha": z in SFHA_ZONES,
                "description": ZONE_DESCRIPTIONS.get(z, "Flood zone " + z),
            }
            for z, cnt in sorted(zone_counts.items(), key=lambda x: -x[1])
        ]

        return {
            "county_fips": county_fips,
            "dominant_zone": dominant,
            "is_sfha": sfha,
            "zone_description": ZONE_DESCRIPTIONS.get(dominant, f"Flood zone {dominant}"),
            "zones_present": zones_present[:6],
            "sfha_claim_pct": round(
                sum(v for k, v in zone_counts.items() if k in SFHA_ZONES)
                / sum(zone_counts.values()) * 100, 1
            ) if zone_counts else 0.0,
            "data_source": "OpenFEMA NFIP Claims",
            "note": (
                "Zone derived from historical NFIP claims in this county. "
                "For parcel-level SFHA determination, consult the official FEMA FIRM map."
            ),
        }

    def _flood_zone_fallback(self, county_fips: str) -> dict:
        return {
            "county_fips": county_fips,
            "dominant_zone": "UNKNOWN",
            "is_sfha": None,
            "zone_description": "Flood zone could not be determined from available data.",
            "zones_present": [],
            "sfha_claim_pct": None,
            "data_source": "unavailable",
            "note": "No NFIP claim history found for this county. Consult official FEMA FIRM maps.",
        }

    def _flood_zone_from_cache(self, county_fips: str) -> Optional[dict]:
        try:
            with self._db() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT flood_zone, zone_description, sfha_tf, fetched_at
                        FROM fema.flood_zones
                        WHERE fips_code = %s AND expires_at > NOW()
                        ORDER BY fetched_at DESC LIMIT 1
                    """, (county_fips,))
                    row = cur.fetchone()
                    if row:
                        return {
                            "county_fips": county_fips,
                            "dominant_zone": row["flood_zone"],
                            "is_sfha": row["sfha_tf"],
                            "zone_description": row["zone_description"],
                            "zones_present": [],
                            "sfha_claim_pct": None,
                            "data_source": "cache",
                            "cached_at": str(row["fetched_at"]),
                        }
        except Exception as e:
            logger.debug(f"Cache miss for flood zone {county_fips}: {e}")
        return None

    def _cache_flood_zones(self, county_fips: str, result: dict):
        try:
            with self._db() as conn:
                with conn.cursor() as cur:
                    for z in result.get("zones_present", []):
                        cur.execute("""
                            INSERT INTO fema.flood_zones
                                (fips_code, flood_zone, zone_description, sfha_tf, source_citation)
                            VALUES (%s, %s, %s, %s, %s)
                            ON CONFLICT (fips_code, flood_zone) DO UPDATE
                                SET zone_description = EXCLUDED.zone_description,
                                    sfha_tf = EXCLUDED.sfha_tf,
                                    fetched_at = NOW(),
                                    expires_at = NOW() + INTERVAL '30 days'
                        """, (
                            county_fips,
                            z["zone"],
                            z.get("description"),
                            z.get("is_sfha"),
                            "OpenFEMA NFIP Claims",
                        ))
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to cache flood zones: {e}")

    # ── 2. CRS DISCOUNT LOOKUP ──────────────────────────────
    def get_crs_discount(self, county_fips: str = None,
                         zip_code: str = None) -> dict:
        """
        Return Community Rating System class and discount for a location.
        Queries OpenFEMA CRS Communities dataset.
        """
        if not county_fips and not zip_code:
            raise ValueError("county_fips or zip_code required")

        logger.info(f"Fetching CRS data for FIPS={county_fips} zip={zip_code}")

        filter_parts = []
        if county_fips:
            # OpenFEMA stores county as state+county FIPS
            filter_parts.append(f"countyFips eq '{county_fips}'")
        if zip_code:
            filter_parts.append(f"communityZip eq '{zip_code}'")

        filter_str = " or ".join(filter_parts)
        url = (f"{OPENFEMA_BASE}/FimaCommunityRatingSystemSummary"
               f"?$filter={filter_str}&$top=10")

        try:
            resp = self._sess.get(url, timeout=30)
            resp.raise_for_status()
            communities = resp.json().get("FimaCommunityRatingSystemSummary", [])
        except Exception as e:
            logger.warning(f"CRS fetch failed: {e}")
            communities = []

        if not communities:
            return {
                "county_fips": county_fips,
                "zip_code": zip_code,
                "crs_found": False,
                "message": "No CRS community found. Most communities are not in the CRS program.",
                "sfha_discount_pct": 0,
                "non_sfha_discount_pct": 0,
            }

        # Use best (lowest class = highest discount) community
        best = min(communities, key=lambda c: c.get("communityRatingSystemClass", 10))
        crs_class = best.get("communityRatingSystemClass", 10)

        return {
            "county_fips": county_fips,
            "zip_code": zip_code,
            "crs_found": True,
            "community_id": best.get("communityNumber"),
            "community_name": best.get("communityName"),
            "state": best.get("state"),
            "crs_class": crs_class,
            "class_effective_date": best.get("classEffectiveDate"),
            "sfha_discount_pct": CRS_SFHA_DISCOUNTS.get(crs_class, 0),
            "non_sfha_discount_pct": CRS_NON_SFHA_DISCOUNTS.get(crs_class, 0),
            "interpretation": (
                f"CRS Class {crs_class}: NFIP policyholders in this community "
                f"receive a {CRS_SFHA_DISCOUNTS.get(crs_class, 0)}% premium discount "
                f"inside the SFHA and {CRS_NON_SFHA_DISCOUNTS.get(crs_class, 0)}% outside."
                if crs_class < 10 else
                "CRS Class 10: No discount applies (community not actively participating)."
            ),
        }

    # ── 3. DISASTER DECLARATIONS ─────────────────────────────
    def get_disaster_history(self, county_fips: str,
                              years: int = 20,
                              incident_type: str = None) -> dict:
        """
        Return federal disaster declarations for a county.
        Covers all FEMA disaster types: Flood, Hurricane, Earthquake,
        Fire, Tornado, Winter Storm, etc.
        """
        county_fips = county_fips.zfill(5)
        state_fips  = county_fips[:2]
        cutoff_year = datetime.now().year - years

        logger.info(f"Fetching disaster history for FIPS {county_fips}")

        # Check DB cache first
        cached = self._disasters_from_cache(county_fips, cutoff_year, incident_type)
        if cached["declarations"]:
            return cached

        # Fetch from OpenFEMA
        filter_parts = [
            f"fipsCountyCode eq '{county_fips[2:]}'",   # OpenFEMA uses 3-digit county
            f"fipsStateCode eq '{state_fips}'",
            f"fyDeclared ge {cutoff_year}",
        ]
        if incident_type:
            filter_parts.append(f"incidentType eq '{incident_type}'")

        url = (f"{OPENFEMA_BASE}/DisasterDeclarationsSummaries"
               f"?$filter={' and '.join(filter_parts)}"
               f"&$orderby=declarationDate desc"
               f"&$top=200")
        try:
            resp = self._sess.get(url, timeout=30)
            resp.raise_for_status()
            declarations = resp.json().get("DisasterDeclarationsSummaries", [])
        except Exception as e:
            logger.warning(f"Disaster fetch failed: {e}")
            declarations = []

        # Persist to cache
        self._cache_disasters(county_fips, declarations)

        # Summarise
        return self._summarise_disasters(county_fips, declarations, years)

    def _disasters_from_cache(self, county_fips: str, cutoff_year: int,
                               incident_type: str = None) -> dict:
        try:
            with self._db() as conn:
                with conn.cursor() as cur:
                    q = """
                        SELECT disaster_number, incident_type, declaration_title,
                               incident_begin_date, declaration_date,
                               total_ia_amount, total_pa_amount,
                               ih_program_declared, ia_program_declared
                        FROM fema.disaster_declarations
                        WHERE county_fips = %s
                          AND EXTRACT(YEAR FROM declaration_date) >= %s
                    """
                    params = [county_fips, cutoff_year]
                    if incident_type:
                        q += " AND incident_type = %s"
                        params.append(incident_type)
                    q += " ORDER BY declaration_date DESC"
                    cur.execute(q, params)
                    rows = cur.fetchall()
                    if rows:
                        return self._summarise_disasters(county_fips, rows, 20)
        except Exception as e:
            logger.debug(f"Disaster cache miss: {e}")
        return {"county_fips": county_fips, "declarations": []}

    def _cache_disasters(self, county_fips: str, declarations: list):
        if not declarations:
            return
        try:
            with self._db() as conn:
                with conn.cursor() as cur:
                    for d in declarations:
                        cur.execute("""
                            INSERT INTO fema.disaster_declarations (
                                disaster_number, declaration_type, state,
                                county_fips, county_area_name,
                                incident_type, declaration_title,
                                incident_begin_date, incident_end_date,
                                declaration_date,
                                ih_program_declared, ia_program_declared, pa_program_declared
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                            ON CONFLICT (disaster_number, county_fips) DO NOTHING
                        """, (
                            d.get("disasterNumber"),
                            d.get("declarationType"),
                            d.get("state"),
                            county_fips,
                            d.get("designatedArea"),
                            d.get("incidentType"),
                            d.get("declarationTitle"),
                            d.get("incidentBeginDate", "")[:10] or None,
                            d.get("incidentEndDate", "")[:10] or None,
                            d.get("declarationDate", "")[:10] or None,
                            d.get("ihProgramDeclared", False),
                            d.get("iaProgramDeclared", False),
                            d.get("paProgramDeclared", False),
                        ))
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to cache disasters: {e}")

    def _summarise_disasters(self, county_fips: str, rows: list, years: int) -> dict:
        by_type: dict[str, int] = {}
        recent: list[dict] = []
        total_ia = 0.0

        for r in rows:
            if isinstance(r, dict):
                itype = r.get("incidentType") or r.get("incident_type") or "Other"
                ia    = float(r.get("total_ia_amount") or 0)
                date  = (str(r.get("declarationDate") or r.get("declaration_date") or ""))[:10]
                title = r.get("declarationTitle") or r.get("declaration_title") or itype
                dnum  = r.get("disasterNumber") or r.get("disaster_number")
            else:
                continue
            by_type[itype] = by_type.get(itype, 0) + 1
            total_ia += ia
            if len(recent) < 10:
                recent.append({
                    "disaster_number": dnum,
                    "type": itype,
                    "title": title,
                    "date": date,
                    "ia_amount": ia,
                })

        return {
            "county_fips": county_fips,
            "years_analysed": years,
            "total_declarations": len(rows),
            "by_incident_type": by_type,
            "total_ia_assistance": round(total_ia, 2),
            "most_recent": recent,
            "risk_context": (
                f"This county has had {len(rows)} federal disaster declarations "
                f"in the past {years} years. "
                + (f"Most common type: {max(by_type, key=by_type.get)} "
                   f"({max(by_type.values())} events). " if by_type else "")
                + (f"Total individual assistance: ${total_ia:,.0f}." if total_ia else "")
            ),
        }

    # ── 4. NFIP POLICY STATS ─────────────────────────────────
    def get_nfip_policy_stats(self, zip_code: str) -> dict:
        """
        Return NFIP policy counts and average premium for a zip code.
        Useful for understanding local insurance uptake rates.
        """
        logger.info(f"Fetching NFIP policy stats for zip {zip_code}")

        url = (f"{OPENFEMA_BASE}/FimaNfipPolicies"
               f"?$filter=reportedZipCode eq '{zip_code}'"
               f"&$select=reportedZipCode,countyCode,policyCount,totalInsurancePremiumOfThePolicy"
               f"&$top=5000")

        try:
            resp = self._sess.get(url, timeout=45)
            resp.raise_for_status()
            policies = resp.json().get("FimaNfipPolicies", [])
        except Exception as e:
            logger.warning(f"NFIP policy stats failed: {e}")
            return {"zip_code": zip_code, "error": str(e), "policies_found": 0}

        if not policies:
            return {
                "zip_code": zip_code,
                "policies_found": 0,
                "message": "No active NFIP policies found for this zip code.",
            }

        total_policies = sum(int(p.get("policyCount") or 1) for p in policies)
        premiums = [float(p.get("totalInsurancePremiumOfThePolicy") or 0)
                    for p in policies
                    if p.get("totalInsurancePremiumOfThePolicy")]
        avg_premium = round(sum(premiums) / len(premiums), 2) if premiums else None

        return {
            "zip_code": zip_code,
            "policies_found": total_policies,
            "avg_annual_premium": avg_premium,
            "sample_size": len(policies),
            "note": "Based on active NFIP policies. Does not include private flood policies.",
        }


# ── CLI ──────────────────────────────────────────────────────
def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="FEMA API integration")
    sub = p.add_subparsers(dest="cmd")

    fz = sub.add_parser("flood-zone", help="Flood zone for a county FIPS")
    fz.add_argument("--fips", required=True)

    crs = sub.add_parser("crs", help="CRS discount for a location")
    crs.add_argument("--fips")
    crs.add_argument("--zip")

    dis = sub.add_parser("disasters", help="Disaster history for a county")
    dis.add_argument("--fips", required=True)
    dis.add_argument("--years", type=int, default=20)
    dis.add_argument("--type", dest="incident_type")

    ns = sub.add_parser("nfip-stats", help="NFIP policy stats for a zip")
    ns.add_argument("--zip", required=True)

    ra = sub.add_parser("refresh-all", help="Refresh all FEMA data for a location")
    ra.add_argument("--fips")
    ra.add_argument("--zip")

    args = p.parse_args()
    client = FemaApiClient()

    if args.cmd == "flood-zone":
        print(json.dumps(client.get_flood_zone(args.fips), indent=2))
    elif args.cmd == "crs":
        print(json.dumps(client.get_crs_discount(args.fips, args.zip), indent=2))
    elif args.cmd == "disasters":
        print(json.dumps(client.get_disaster_history(
            args.fips, args.years, args.incident_type), indent=2))
    elif args.cmd == "nfip-stats":
        print(json.dumps(client.get_nfip_policy_stats(args.zip), indent=2))
    elif args.cmd == "refresh-all":
        client = FemaApiClient()
        if args.fips:
            print("Flood zone:", json.dumps(client.get_flood_zone(args.fips), indent=2))
            print("Disasters:",  json.dumps(client.get_disaster_history(args.fips), indent=2))
            if args.zip:
                print("CRS:", json.dumps(client.get_crs_discount(args.fips, args.zip), indent=2))
        if args.zip:
            print("NFIP stats:", json.dumps(client.get_nfip_policy_stats(args.zip), indent=2))
    else:
        p.print_help()


if __name__ == "__main__":
    main()