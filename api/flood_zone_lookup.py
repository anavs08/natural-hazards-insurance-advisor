"""
FEMA Flood Zone Lookup
Natural Hazards Insurance Advisor

Resolves a location to its FEMA flood zone using:
  1. FEMA National Flood Hazard Layer (NFHL) ArcGIS REST API
     — returns FLD_ZONE, ZONE_SUBTY, STATIC_BFE for a lat/lon point
  2. US Census Geocoder
     — resolves county FIPS centroid to lat/lon when only FIPS is known

FEMA NFHL API docs:
  https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer

Census Geocoder:
  https://geocoding.geo.census.gov/geocoder/

No API key required for either service.
"""

import logging
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ============================================================
# CONSTANTS
# ============================================================

NFHL_FLOOD_ZONE_URL = (
    "https://hazards.fema.gov/arcgis/rest/services/public/NFHL"
    "/MapServer/28/query"
)

CENSUS_GEOCODER_URL = (
    "https://geocoding.geo.census.gov/geocoder/locations/address"
)

# County centroids for common counties (fallback if Census geocoder is slow)
# Format: fips -> (lat, lon)
COUNTY_CENTROIDS = {
    "48201": (29.8468, -95.2686),   # Harris County TX (Houston)
    "22071": (29.9511, -90.0715),   # Orleans Parish LA (New Orleans)
    "12086": (25.5516, -80.6327),   # Miami-Dade FL
    "06037": (34.0522, -118.2437),  # Los Angeles CA
    "17031": (41.8781, -87.6298),   # Cook County IL (Chicago)
    "48113": (32.7767, -96.7970),   # Dallas County TX
    "04013": (33.4484, -112.0740),  # Maricopa County AZ
    "06073": (32.7157, -117.1611),  # San Diego CA
    "48029": (29.4241, -98.4936),   # Bexar County TX (San Antonio)
    "12057": (27.9944, -82.4451),   # Hillsborough FL (Tampa)
}

# FEMA flood zones and their risk levels
ZONE_RISK = {
    # High risk — Special Flood Hazard Areas (SFHA)
    "A":   ("high", "Special Flood Hazard Area — 1% annual chance flood"),
    "AE":  ("high", "Special Flood Hazard Area with Base Flood Elevation"),
    "AO":  ("high", "Special Flood Hazard Area — shallow flooding, sheet flow"),
    "AH":  ("high", "Special Flood Hazard Area — shallow ponding"),
    "AR":  ("high", "Special Flood Hazard Area — levee under restoration"),
    "A99": ("high", "Special Flood Hazard Area — protected by federal project"),
    "V":   ("high", "Coastal Special Flood Hazard Area"),
    "VE":  ("high", "Coastal Special Flood Hazard Area with Base Flood Elevation"),
    # Moderate risk
    "X":   ("moderate", "Moderate or minimal flood hazard"),
    "B":   ("moderate", "Moderate flood hazard (older designation)"),
    "C":   ("low",      "Minimal flood hazard (older designation)"),
    # Undetermined
    "D":   ("undetermined", "Possible but undetermined flood hazard"),
}

HIGH_RISK_ZONES = {"A", "AE", "AO", "AH", "AR", "A99", "V", "VE"}


# ============================================================
# CENSUS GEOCODER — FIPS centroid to lat/lon
# ============================================================

def fips_to_latlon(county_fips: str, timeout: int = 8) -> Optional[tuple[float, float]]:
    """
    Convert a county FIPS code to approximate lat/lon using the county centroid.

    First checks a hardcoded lookup table for speed, then falls back to
    the Census TIGERweb REST API for county geometry centroids.

    Returns (lat, lon) or None if lookup fails.
    """
    # Fast path — hardcoded centroids for common counties
    if county_fips in COUNTY_CENTROIDS:
        lat, lon = COUNTY_CENTROIDS[county_fips]
        logger.debug(f"FIPS {county_fips} → ({lat}, {lon}) [cached centroid]")
        return lat, lon

    # Slow path — Census TIGERweb for county centroid
    state_fips = county_fips[:2]
    county_code = county_fips[2:]

    try:
        url = (
            f"https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb"
            f"/tigerWMS_Current/MapServer/86/query"
        )
        params = {
            "where": f"STATE='{state_fips}' AND COUNTY='{county_code}'",
            "outFields": "CENTLAT,CENTLON",
            "returnGeometry": "false",
            "f": "json",
        }
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        features = data.get("features", [])
        if features:
            attrs = features[0].get("attributes", {})
            lat = float(attrs.get("CENTLAT", 0))
            lon = float(attrs.get("CENTLON", 0))
            if lat and lon:
                logger.info(f"FIPS {county_fips} → ({lat}, {lon}) [Census TIGERweb]")
                return lat, lon

    except Exception as e:
        logger.warning(f"Census TIGERweb lookup failed for FIPS {county_fips}: {e}")

    return None


# ============================================================
# FEMA NFHL FLOOD ZONE LOOKUP
# ============================================================

def lookup_flood_zone(
    lat: float,
    lon: float,
    timeout: int = 10,
    retries: int = 2,
) -> dict:
    """
    Query FEMA's National Flood Hazard Layer (NFHL) for the flood zone
    at the given lat/lon coordinate.

    Returns a dict with:
      fld_zone        — FEMA flood zone code (e.g. "AE", "X")
      zone_subtype    — additional designation if available
      static_bfe      — Base Flood Elevation in feet (if available)
      risk_level      — "high" | "moderate" | "low" | "undetermined"
      risk_label      — human-readable label
      is_sfha         — True if Special Flood Hazard Area
      source          — citation string
      ok              — True if successful
      error           — error message if not ok
    """
    params = {
        "geometry": f"{lon},{lat}",
        "geometryType": "esriGeometryPoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "FLD_ZONE,ZONE_SUBTY,STATIC_BFE",
        "returnGeometry": "false",
        "f": "json",
    }

    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                NFHL_FLOOD_ZONE_URL,
                params=params,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            features = data.get("features", [])
            if not features:
                return {
                    "ok": False,
                    "fld_zone": None,
                    "error": (
                        f"No FEMA flood zone data found for ({lat:.4f}, {lon:.4f}). "
                        "This area may not be mapped yet (Zone D) or coordinates "
                        "may be outside the US."
                    ),
                    "source": "FEMA National Flood Hazard Layer (NFHL)",
                }

            attrs = features[0].get("attributes", {})
            fld_zone = (attrs.get("FLD_ZONE") or "").strip().upper()
            zone_subty = (attrs.get("ZONE_SUBTY") or "").strip()
            static_bfe = attrs.get("STATIC_BFE")

            # Clean up BFE
            if static_bfe is not None:
                try:
                    static_bfe = float(static_bfe)
                    if static_bfe <= -9999:
                        static_bfe = None
                except (ValueError, TypeError):
                    static_bfe = None

            # Risk classification
            risk_level, risk_description = ZONE_RISK.get(
                fld_zone, ("undetermined", f"Zone {fld_zone} — consult FEMA flood map")
            )
            is_sfha = fld_zone in HIGH_RISK_ZONES

            return {
                "ok": True,
                "fld_zone": fld_zone,
                "zone_subtype": zone_subty or None,
                "static_bfe_ft": static_bfe,
                "risk_level": risk_level,
                "risk_description": risk_description,
                "is_sfha": is_sfha,
                "coordinates_queried": {"lat": lat, "lon": lon},
                "source": (
                    "FEMA National Flood Hazard Layer (NFHL) via ArcGIS REST API. "
                    "Flood zone determinations are official only when obtained via a "
                    "Flood Insurance Rate Map (FIRM) or Letter of Map Amendment (LOMA). "
                    "Consult a licensed surveyor or floodplain manager for official determinations."
                ),
            }

        except requests.Timeout:
            last_error = f"FEMA NFHL API timed out (attempt {attempt + 1})"
            logger.warning(last_error)
            if attempt < retries:
                time.sleep(1)
        except requests.HTTPError as e:
            last_error = f"FEMA NFHL API HTTP error: {e}"
            logger.warning(last_error)
            break
        except Exception as e:
            last_error = f"FEMA NFHL API error: {e}"
            logger.warning(last_error)
            break

    return {
        "ok": False,
        "fld_zone": None,
        "error": last_error or "Unknown error querying FEMA NFHL API",
        "source": "FEMA National Flood Hazard Layer (NFHL)",
    }


# ============================================================
# HIGH-LEVEL: FIPS → FLOOD ZONE
# ============================================================

def get_flood_zone_for_fips(county_fips: str) -> dict:
    """
    Get the FEMA flood zone for a county FIPS code.

    Uses the county centroid as the query point — this gives the
    representative flood zone for the county center, not a specific
    property. For property-level accuracy, lat/lon should be used directly.

    Returns the same dict as lookup_flood_zone() with an additional
    'centroid_used' field.
    """
    latlon = fips_to_latlon(county_fips)
    if latlon is None:
        return {
            "ok": False,
            "fld_zone": None,
            "error": f"Could not resolve county FIPS {county_fips} to coordinates.",
            "source": "FEMA NFHL / Census TIGERweb",
        }

    lat, lon = latlon
    result = lookup_flood_zone(lat, lon)
    result["centroid_used"] = True
    result["centroid_lat"] = lat
    result["centroid_lon"] = lon
    result["note"] = (
        "Flood zone shown is for the county centroid, not a specific property. "
        "Provide lat/lon for property-level zone determination."
    )
    return result


# ============================================================
# ZONE SCORE FOR COMPOSITE
# ============================================================

def zone_to_score(fld_zone: Optional[str]) -> float:
    """
    Convert a FEMA flood zone to a 0-100 score for use in composite.
      High risk (A/V zones)    → 80-100
      Moderate risk (X shaded) → 40-60
      Low risk (X unshaded)    → 10-20
      Undetermined (D)         → 50 (assume moderate)
      Unknown / None           → 0 (excluded from composite)
    """
    if not fld_zone:
        return 0.0

    zone = fld_zone.strip().upper()

    if zone in ("V", "VE"):
        return 100.0   # Coastal SFHA — highest risk
    if zone in ("A", "AE"):
        return 85.0    # Standard SFHA
    if zone in ("AO", "AH"):
        return 75.0    # Shallow flooding SFHA
    if zone in ("AR", "A99"):
        return 65.0    # SFHA with mitigating factors
    if zone in ("X", "B"):
        return 25.0    # Moderate/minimal risk
    if zone == "C":
        return 10.0    # Minimal risk
    if zone == "D":
        return 50.0    # Undetermined — assume moderate
    return 0.0         # Unknown


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)

    print("\n=== Harris County TX (centroid) ===")
    result = get_flood_zone_for_fips("48201")
    print(json.dumps(result, indent=2))

    print("\n=== Direct lat/lon (Houston downtown) ===")
    result = lookup_flood_zone(29.7604, -95.3698)
    print(json.dumps(result, indent=2))

    print("\n=== Miami-Dade FL ===")
    result = get_flood_zone_for_fips("12086")
    print(json.dumps(result, indent=2))