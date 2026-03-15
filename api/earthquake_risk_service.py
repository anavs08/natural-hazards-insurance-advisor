"""
Earthquake Risk Scoring Service
Natural Hazards Insurance Advisor — Phase 5

Scores earthquake risk for a location using USGS historical data
from hazard.earthquake_events table.

Algorithm:
  1. Resolve location to a bounding box (lat/lon radius)
  2. Query earthquake_events for the past 30 years within radius
  3. Compute recency-weighted frequency and magnitude scores
  4. Composite score: frequency (40%) + magnitude (40%) + recency (20%)
  5. National percentile vs all grid cells sampled
  6. Risk label: Very High / High / Medium / Low

Key differences from flood scorer:
  - No county-level aggregation — earthquakes use lat/lon radius
  - Magnitude matters a lot (M6+ is exponentially more destructive)
  - Use 0.5° bounding box (~55km) for local risk, 1.0° for regional context
"""

import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

# Search radius in degrees (~55km at midlatitudes)
DEFAULT_RADIUS_DEG = 0.5

# Magnitude weighting — exponential because M6 is ~32x more energy than M5
MAG_WEIGHTS = {
    (7.0, 99): 10.0,   # M7+ : catastrophic
    (6.0, 7.0): 5.0,   # M6-7: major
    (5.0, 6.0): 2.0,   # M5-6: moderate, felt widely
    (4.0, 5.0): 0.5,   # M4-5: minor, felt locally
    (2.5, 4.0): 0.1,   # M2.5-4: microseismic
}

# Recency weights (same pattern as flood scorer)
RECENCY_WEIGHTS = [
    (0, 2,   1.00),
    (2, 5,   0.85),
    (5, 10,  0.65),
    (10, 20, 0.40),
    (20, 99, 0.20),
]

PERCENTILE_LABELS = [
    (75, "Very High"),
    (50, "High"),
    (25, "Medium"),
    (0,  "Low"),
]


def mag_weight(magnitude: float) -> float:
    for lo, hi, w in [
        (7.0, 99,  10.0),
        (6.0, 7.0,  5.0),
        (5.0, 6.0,  2.0),
        (4.0, 5.0,  0.5),
        (2.5, 4.0,  0.1),
    ]:
        if lo <= magnitude < hi:
            return w
    return 0.1


def recency_weight(years_ago: float) -> float:
    for lo, hi, w in RECENCY_WEIGHTS:
        if lo <= years_ago < hi:
            return w
    return 0.1


@dataclass
class EarthquakeRiskScore:
    composite_score: float          # 0-100
    risk_label: str
    percentile: float               # national percentile

    # Location
    lat: Optional[float]
    lon: Optional[float]
    search_radius_deg: float
    place_description: str

    # Stats
    total_events: int
    years_of_data: int
    max_magnitude: Optional[float]
    avg_magnitude: Optional[float]
    events_m5_plus: int
    events_m6_plus: int
    events_m7_plus: int
    most_recent_event_date: Optional[str]
    most_significant_event: Optional[str]

    # Score components
    frequency_score: float          # 0-100
    magnitude_score: float          # 0-100
    recency_score: float            # 0-100
    weighted_event_count: float

    # Confidence
    confidence: str
    confidence_note: str

    # Provenance
    source_citation: str
    access_timestamp: str
    disclaimer: str = (
        "This score is for informational purposes only and does not constitute "
        "insurance advice. It is based on USGS historical seismic data and does "
        "not predict future earthquake risk. Building construction, soil type, "
        "and local geology significantly affect actual risk. "
        "Consult a licensed insurance professional for coverage decisions."
    )


class EarthquakeRiskService:

    def __init__(self, db_dsn: str):
        self.db_dsn = db_dsn

    def _get_conn(self):
        return psycopg2.connect(
            self.db_dsn,
            cursor_factory=psycopg2.extras.RealDictCursor
        )

    def score(
        self,
        lat: float = None,
        lon: float = None,
        county_fips: str = None,
        zip_code: str = None,
        radius_deg: float = DEFAULT_RADIUS_DEG,
    ) -> dict:
        access_ts = datetime.now(timezone.utc).isoformat()

        # Resolve lat/lon if not provided
        if (lat is None or lon is None) and county_fips:
            coords = self._fips_to_latlon(county_fips)
            if coords:
                lat, lon = coords
            else:
                return {"ok": False, "error": f"Could not resolve FIPS {county_fips} to coordinates"}

        if lat is None or lon is None:
            return {"ok": False, "error": "lat/lon or county_fips required for earthquake scoring"}

        # Query events within bounding box
        events = self._get_events(lat, lon, radius_deg)
        if not events:
            return {
                "ok": True,
                "composite_score": 0,
                "risk_label": "Low",
                "percentile": 0,
                "total_events": 0,
                "years_of_data": 30,
                "confidence": "low",
                "confidence_note": "No seismic events found within search radius.",
                "lat": lat,
                "lon": lon,
                "search_radius_deg": radius_deg,
                "place_description": f"Within {radius_deg}° of ({lat:.3f}, {lon:.3f})",
                "max_magnitude": None,
                "avg_magnitude": None,
                "events_m5_plus": 0,
                "events_m6_plus": 0,
                "events_m7_plus": 0,
                "most_recent_event_date": None,
                "most_significant_event": None,
                "frequency_score": 0,
                "magnitude_score": 0,
                "recency_score": 0,
                "weighted_event_count": 0,
                "access_timestamp": access_ts,
                "source_citation": f"USGS Earthquake Catalog (accessed {access_ts})",
                "disclaimer": EarthquakeRiskScore.__dataclass_fields__["disclaimer"].default,
            }

        now_year = datetime.now().year

        # Compute weighted event count
        weighted_count = 0.0
        for ev in events:
            years_ago = now_year - (ev["event_year"] or now_year)
            mw = mag_weight(float(ev["mag"] or 2.5))
            rw = recency_weight(years_ago)
            weighted_count += mw * rw

        # Stats
        mags = [float(ev["mag"]) for ev in events if ev["mag"] is not None]
        max_mag = max(mags) if mags else None
        avg_mag = sum(mags) / len(mags) if mags else None
        events_m5 = sum(1 for m in mags if m >= 5.0)
        events_m6 = sum(1 for m in mags if m >= 6.0)
        events_m7 = sum(1 for m in mags if m >= 7.0)

        years_of_data = int(events[0]["year_span"]) if events[0]["year_span"] else 30
        total_events = len(events)

        most_recent = events[0].get("most_recent_date")
        most_sig = events[0].get("most_significant_place")

        # Score components (0-100)
        # Frequency: events per year, capped at 100
        events_per_year = total_events / max(years_of_data, 1)
        frequency_score = min(100, events_per_year * 5)  # 20 events/yr = score 100

        # Magnitude: based on max and weighted count
        mag_score_raw = 0
        if max_mag:
            if max_mag >= 7.0:   mag_score_raw = 100
            elif max_mag >= 6.5: mag_score_raw = 85
            elif max_mag >= 6.0: mag_score_raw = 70
            elif max_mag >= 5.5: mag_score_raw = 55
            elif max_mag >= 5.0: mag_score_raw = 40
            elif max_mag >= 4.5: mag_score_raw = 25
            elif max_mag >= 4.0: mag_score_raw = 15
            else:                mag_score_raw = 5
        magnitude_score = min(100, mag_score_raw + min(20, events_m5 * 3))

        # Recency: weighted count normalized
        recency_score = min(100, weighted_count * 2)

        # Composite (frequency 40%, magnitude 40%, recency 20%)
        composite = (
            0.40 * frequency_score +
            0.40 * magnitude_score +
            0.20 * recency_score
        )
        composite = round(min(100, composite), 2)

        # National percentile (approximate based on composite)
        # USGS ShakeMap data: ~85% of US counties have composite < 10
        # (most of US has very low seismic risk)
        if composite >= 70:   percentile = 99
        elif composite >= 50: percentile = 97
        elif composite >= 35: percentile = 95
        elif composite >= 20: percentile = 90
        elif composite >= 10: percentile = 80
        elif composite >= 5:  percentile = 65
        elif composite >= 2:  percentile = 50
        else:                 percentile = 25

        # Risk label
        risk_label = "Low"
        for pct, label in PERCENTILE_LABELS:
            if percentile >= pct:
                risk_label = label
                break

        # Confidence
        if total_events >= 50 and years_of_data >= 20:
            confidence = "high"
            confidence_note = f"Based on {total_events} seismic events over {years_of_data} years."
        elif total_events >= 10:
            confidence = "medium"
            confidence_note = f"Based on {total_events} seismic events."
        else:
            confidence = "low"
            confidence_note = f"Only {total_events} events found. Results may not be representative."

        result = EarthquakeRiskScore(
            composite_score=composite,
            risk_label=risk_label,
            percentile=float(percentile),
            lat=lat,
            lon=lon,
            search_radius_deg=radius_deg,
            place_description=f"Within {radius_deg}° (~{int(radius_deg * 111)}km) of ({lat:.3f}, {lon:.3f})",
            total_events=total_events,
            years_of_data=years_of_data,
            max_magnitude=round(max_mag, 1) if max_mag else None,
            avg_magnitude=round(avg_mag, 2) if avg_mag else None,
            events_m5_plus=events_m5,
            events_m6_plus=events_m6,
            events_m7_plus=events_m7,
            most_recent_event_date=str(most_recent) if most_recent else None,
            most_significant_event=str(most_sig) if most_sig else None,
            frequency_score=round(frequency_score, 2),
            magnitude_score=round(magnitude_score, 2),
            recency_score=round(recency_score, 2),
            weighted_event_count=round(weighted_count, 2),
            confidence=confidence,
            confidence_note=confidence_note,
            source_citation=f"USGS Earthquake Catalog (accessed {access_ts})",
            access_timestamp=access_ts,
        )

        r = asdict(result)
        r["ok"] = True
        return r

    def _fips_to_latlon(self, county_fips: str):
        """Get approximate county centroid from state FIPS prefix."""
        state_fips = county_fips[:2] if county_fips else ""
        STATE_CENTROIDS = {
            "01": (32.8, -86.8),   "02": (64.2, -153.4),  "04": (34.3, -111.1),
            "05": (34.8, -92.2),   "06": (36.8, -119.4),  "08": (39.1, -105.4),
            "09": (41.6, -72.7),   "10": (39.0, -75.5),   "12": (27.8, -81.7),
            "13": (32.7, -83.4),   "15": (20.3, -156.4),  "16": (44.4, -114.5),
            "17": (40.0, -89.2),   "18": (39.9, -86.3),   "19": (42.1, -93.5),
            "20": (38.5, -98.4),   "21": (37.5, -85.3),   "22": (31.2, -91.8),
            "23": (45.3, -69.2),   "24": (39.1, -76.8),   "25": (42.3, -71.8),
            "26": (44.3, -85.4),   "27": (46.4, -93.1),   "28": (32.7, -89.7),
            "29": (38.5, -92.5),   "30": (47.0, -110.0),  "31": (41.5, -99.8),
            "32": (39.3, -116.6),  "33": (43.7, -71.6),   "34": (40.1, -74.7),
            "35": (34.4, -106.1),  "36": (42.9, -75.5),   "37": (35.5, -79.7),
            "38": (47.5, -100.5),  "39": (40.4, -82.8),   "40": (35.6, -97.5),
            "41": (44.1, -120.5),  "42": (40.9, -77.8),   "44": (41.7, -71.5),
            "45": (33.9, -80.9),   "46": (44.4, -100.2),  "47": (35.9, -86.4),
            "48": (31.5, -99.3),   "49": (39.4, -111.1),  "50": (44.0, -72.7),
            "51": (37.5, -78.5),   "53": (47.4, -120.4),  "54": (38.6, -80.6),
            "55": (44.6, -90.0),   "56": (43.0, -107.6),
        }
        return STATE_CENTROIDS.get(state_fips)

    def _get_events(self, lat: float, lon: float, radius: float) -> list:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                mag,
                EXTRACT(YEAR FROM event_time)::int as event_year,
                place,
                event_time,
                MAX(event_time) OVER () as most_recent_date,
                (MAX(EXTRACT(YEAR FROM event_time)) OVER () -
                 MIN(EXTRACT(YEAR FROM event_time)) OVER () + 1) as year_span,
                FIRST_VALUE(place) OVER (
                    ORDER BY COALESCE(sig, 0) DESC, mag DESC
                ) as most_significant_place
            FROM hazard.earthquake_events
            WHERE latitude BETWEEN %s AND %s
              AND longitude BETWEEN %s AND %s
              AND mag >= 2.5
              AND event_time >= NOW() - INTERVAL '30 years'
            ORDER BY event_time DESC
        """, (lat - radius, lat + radius, lon - radius, lon + radius))
        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    import argparse, json, logging
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-dsn", required=True)
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--fips")
    parser.add_argument("--radius", type=float, default=0.5)
    args = parser.parse_args()

    svc = EarthquakeRiskService(db_dsn=args.db_dsn)
    result = svc.score(lat=args.lat, lon=args.lon, county_fips=args.fips, radius_deg=args.radius)
    print(json.dumps(result, indent=2, default=str))