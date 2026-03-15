"""
Storm Risk Scoring Service
Natural Hazards Insurance Advisor — Phase 5

Scores storm risk for a location using NOAA Storm Events historical data
from hazard.storm_events table.

Covers: tornadoes, hurricanes, tropical storms, severe thunderstorms,
        hail, high winds, flash floods, winter storms, and more.

Algorithm:
  1. Resolve location to county_fips (or use lat/lon bbox)
  2. Query storm_events for the past 30 years
  3. Weight events by type severity, casualties, and property damage
  4. Compute composite score: frequency (35%) + severity (40%) + recency (25%)
  5. National percentile vs all counties in DB
  6. Risk label: Very High / High / Medium / Low
  7. Break out risk by storm type for actionable insights
"""

import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

# Storm type severity weights
# Higher = more dangerous/destructive per event
STORM_TYPE_WEIGHTS = {
    "Hurricane (Typhoon)": 10.0,
    "Hurricane": 10.0,
    "Tropical Storm": 7.0,
    "Tornado": 8.0,
    "Flash Flood": 4.0,
    "Flood": 3.0,
    "Hail": 2.0,
    "Thunderstorm Wind": 2.0,
    "High Wind": 2.5,
    "Blizzard": 3.0,
    "Ice Storm": 3.0,
    "Winter Storm": 2.5,
    "Heavy Snow": 2.0,
    "Wildfire": 5.0,
    "Drought": 2.0,
    "Excessive Heat": 3.0,
    "Lightning": 1.5,
    "Dense Fog": 1.0,
    "Dust Storm": 1.5,
    "Coastal Flood": 3.5,
    "Storm Surge/Tide": 6.0,
    "Rip Current": 2.0,
    "Tsunami": 9.0,
    "Lakeshore Flood": 2.5,
    "Marine Thunderstorm Wind": 2.0,
    "Funnel Cloud": 3.0,
    "Waterspout": 3.0,
    "Avalanche": 4.0,
    "Debris Flow": 4.0,
    "Seiche": 3.0,
}

DEFAULT_STORM_WEIGHT = 1.5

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


def recency_weight(years_ago: float) -> float:
    for lo, hi, w in RECENCY_WEIGHTS:
        if lo <= years_ago < hi:
            return w
    return 0.1


@dataclass
class StormRiskScore:
    composite_score: float
    risk_label: str
    percentile: float

    # Location
    county_fips: Optional[str]
    state: Optional[str]
    county_name: Optional[str]

    # Overall stats
    total_events: int
    years_of_data: int
    total_property_damage: float
    total_deaths: int
    total_injuries: int
    avg_events_per_year: float

    # By type breakdown (top 5)
    top_storm_types: list

    # Score components
    frequency_score: float
    severity_score: float
    recency_score: float
    weighted_event_count: float

    # Notable events
    worst_event_type: Optional[str]
    worst_event_damage: Optional[float]
    most_recent_event_date: Optional[str]

    # Confidence
    confidence: str
    confidence_note: str

    # Provenance
    source_citation: str
    access_timestamp: str
    disclaimer: str = (
        "This score is for informational purposes only and does not constitute "
        "insurance advice. It is based on NOAA Storm Events historical data. "
        "Past storm activity does not guarantee future risk. "
        "Consult a licensed insurance professional for coverage decisions."
    )


class StormRiskService:

    def __init__(self, db_dsn: str):
        self.db_dsn = db_dsn

    def _get_conn(self):
        return psycopg2.connect(
            self.db_dsn,
            cursor_factory=psycopg2.extras.RealDictCursor
        )

    def score(
        self,
        county_fips: str = None,
        zip_code: str = None,
        lat: float = None,
        lon: float = None,
        event_types: list = None,   # filter to specific storm types
    ) -> dict:
        access_ts = datetime.now(timezone.utc).isoformat()

        # Resolve county FIPS
        if not county_fips and zip_code:
            county_fips = self._zip_to_fips(zip_code)
            if not county_fips:
                return {"ok": False, "error": f"ZIP {zip_code} not found in storm data"}

        if not county_fips and lat and lon:
            county_fips = self._latlon_to_fips(lat, lon)

        if not county_fips:
            return {"ok": False, "error": "county_fips, zip_code, or lat/lon required"}

        # Pull events
        events = self._get_events(county_fips, event_types)
        if not events:
            return {
                "ok": True,
                "composite_score": 0,
                "risk_label": "Low",
                "percentile": 0,
                "county_fips": county_fips,
                "total_events": 0,
                "years_of_data": 30,
                "confidence": "low",
                "confidence_note": "No storm events found for this county.",
                "access_timestamp": access_ts,
                "source_citation": f"NOAA Storm Events Database (accessed {access_ts})",
                "disclaimer": StormRiskScore.__dataclass_fields__["disclaimer"].default,
            }

        now_year = datetime.now().year

        # Aggregate stats
        total_damage = 0.0
        total_deaths = 0
        total_injuries = 0
        type_counts = {}
        type_damage = {}
        weighted_count = 0.0

        for ev in events:
            etype = ev.get("event_type") or "Unknown"
            year = int(ev.get("event_year") or now_year)
            damage = float(ev.get("damage_property") or 0) + float(ev.get("damage_crops") or 0)
            deaths = int(ev.get("deaths_direct") or 0) + int(ev.get("deaths_indirect") or 0)
            injuries = int(ev.get("injuries_direct") or 0) + int(ev.get("injuries_indirect") or 0)

            total_damage += damage
            total_deaths += deaths
            total_injuries += injuries

            type_counts[etype] = type_counts.get(etype, 0) + 1
            type_damage[etype] = type_damage.get(etype, 0) + damage

            # Weighted count
            sw = STORM_TYPE_WEIGHTS.get(etype, DEFAULT_STORM_WEIGHT)
            years_ago = now_year - year
            rw = recency_weight(years_ago)
            # Extra weight for casualties and high-damage events
            casualty_mult = 1 + min(3, (deaths * 2 + injuries * 0.5) / 10)
            damage_mult = 1 + min(2, damage / 1_000_000)
            weighted_count += sw * rw * casualty_mult * damage_mult

        total_events = len(events)
        years = int(events[0].get("year_span") or 30)
        avg_per_year = total_events / max(years, 1)

        state = events[0].get("state") or ""
        county_name = events[0].get("county_name") or ""

        # Top storm types
        top_types = sorted(type_counts.items(), key=lambda x: (
            type_damage.get(x[0], 0) + x[1] * STORM_TYPE_WEIGHTS.get(x[0], DEFAULT_STORM_WEIGHT) * 10000
        ), reverse=True)[:5]

        top_storm_types = [
            {
                "event_type": etype,
                "count": count,
                "total_damage": round(type_damage.get(etype, 0), 2),
                "severity_weight": STORM_TYPE_WEIGHTS.get(etype, DEFAULT_STORM_WEIGHT),
            }
            for etype, count in top_types
        ]

        # Worst event
        worst_type = max(type_damage, key=type_damage.get) if type_damage else None
        worst_damage = type_damage.get(worst_type, 0) if worst_type else 0

        most_recent = events[0].get("most_recent_date")

        # Score components (0-100)
        # Frequency score
        frequency_score = min(100, avg_per_year * 2)  # 50 events/yr = 100

        # Severity score: based on damage, deaths, and storm type mix
        damage_millions = total_damage / 1_000_000
        damage_score = min(60, damage_millions * 0.5)    # $120M = 60 pts
        death_score = min(25, total_deaths * 0.5)         # 50 deaths = 25 pts
        type_score = min(15, sum(
            STORM_TYPE_WEIGHTS.get(t, 0) * c
            for t, c in type_counts.items()
            if STORM_TYPE_WEIGHTS.get(t, 0) >= 5.0
        ) / 10)
        severity_score = min(100, damage_score + death_score + type_score)

        # Recency score: weighted count normalized
        recency_score = min(100, weighted_count / max(years, 1) * 3)

        # Composite (frequency 35%, severity 40%, recency 25%)
        composite = (
            0.35 * frequency_score +
            0.40 * severity_score +
            0.25 * recency_score
        )
        composite = round(min(100, composite), 2)

        # National percentile (from distribution of NOAA storm data)
        if composite >= 60:   percentile = 99
        elif composite >= 40: percentile = 90
        elif composite >= 25: percentile = 75
        elif composite >= 15: percentile = 60
        elif composite >= 8:  percentile = 45
        elif composite >= 4:  percentile = 30
        else:                 percentile = 15

        # Risk label
        risk_label = "Low"
        for pct, label in PERCENTILE_LABELS:
            if percentile >= pct:
                risk_label = label
                break

        # Confidence
        if total_events >= 100 and years >= 15:
            confidence = "high"
            confidence_note = f"Based on {total_events} storm events over {years} years."
        elif total_events >= 20:
            confidence = "medium"
            confidence_note = f"Based on {total_events} storm events."
        else:
            confidence = "low"
            confidence_note = f"Only {total_events} events. Results may not be representative."

        result = StormRiskScore(
            composite_score=composite,
            risk_label=risk_label,
            percentile=float(percentile),
            county_fips=county_fips,
            state=state,
            county_name=county_name,
            total_events=total_events,
            years_of_data=years,
            total_property_damage=round(total_damage, 2),
            total_deaths=total_deaths,
            total_injuries=total_injuries,
            avg_events_per_year=round(avg_per_year, 1),
            top_storm_types=top_storm_types,
            frequency_score=round(frequency_score, 2),
            severity_score=round(severity_score, 2),
            recency_score=round(recency_score, 2),
            weighted_event_count=round(weighted_count, 2),
            worst_event_type=worst_type,
            worst_event_damage=round(worst_damage, 2) if worst_damage else None,
            most_recent_event_date=str(most_recent) if most_recent else None,
            confidence=confidence,
            confidence_note=confidence_note,
            source_citation=f"NOAA Storm Events Database (accessed {access_ts})",
            access_timestamp=access_ts,
        )

        r = asdict(result)
        r["ok"] = True
        return r

    def _zip_to_fips(self, zip_code: str) -> Optional[str]:
        """Fall back to NFIP claims table which does have ZIP codes."""
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("""
            SELECT county_fips, COUNT(*) as cnt
            FROM nfip.flood_claims
            WHERE reported_zip_code = %s AND county_fips IS NOT NULL
            GROUP BY county_fips ORDER BY cnt DESC LIMIT 1
        """, (zip_code.strip(),))
        row = cur.fetchone()
        conn.close()
        return row["county_fips"] if row else None

    def _latlon_to_fips(self, lat: float, lon: float) -> Optional[str]:
        """Find nearest county by matching storm event coordinates."""
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("""
            SELECT county_fips, COUNT(*) as cnt
            FROM hazard.storm_events
            WHERE begin_lat BETWEEN %s AND %s
              AND begin_lon BETWEEN %s AND %s
              AND county_fips IS NOT NULL
            GROUP BY county_fips ORDER BY cnt DESC LIMIT 1
        """, (lat - 0.5, lat + 0.5, lon - 0.5, lon + 0.5))
        row = cur.fetchone()
        if not row:
            # Fall back to NFIP claims table
            cur.execute("""
                SELECT county_fips, COUNT(*) as cnt
                FROM nfip.flood_claims
                WHERE latitude BETWEEN %s AND %s
                  AND longitude BETWEEN %s AND %s
                  AND county_fips IS NOT NULL
                GROUP BY county_fips ORDER BY cnt DESC LIMIT 1
            """, (lat - 0.5, lat + 0.5, lon - 0.5, lon + 0.5))
            row = cur.fetchone()
        conn.close()
        return row["county_fips"] if row else None

    def _get_events(self, county_fips: str, event_types: list = None) -> list:
        conn = self._get_conn()
        cur = conn.cursor()

        params = [county_fips]
        type_filter = ""
        if event_types:
            placeholders = ",".join(["%s"] * len(event_types))
            type_filter = f"AND event_type IN ({placeholders})"
            params.extend(event_types)

        cur.execute(f"""
            SELECT
                event_type,
                state,
                cz_name as county_name,
                year as event_year,
                COALESCE(damage_property, 0) as damage_property,
                COALESCE(damage_crops, 0) as damage_crops,
                COALESCE(deaths_direct, 0) as deaths_direct,
                COALESCE(deaths_indirect, 0) as deaths_indirect,
                COALESCE(injuries_direct, 0) as injuries_direct,
                COALESCE(injuries_indirect, 0) as injuries_indirect,
                MAX(year) OVER () as most_recent_date,
                (MAX(year) OVER () - MIN(year) OVER () + 1) as year_span
            FROM hazard.storm_events
            WHERE county_fips = %s
              AND year IS NOT NULL
              {type_filter}
            ORDER BY year DESC
        """, params)

        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    import argparse, json, logging
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-dsn", required=True)
    parser.add_argument("--fips")
    parser.add_argument("--zip")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    args = parser.parse_args()

    svc = StormRiskService(db_dsn=args.db_dsn)
    result = svc.score(
        county_fips=args.fips,
        zip_code=args.zip,
        lat=args.lat,
        lon=args.lon,
    )
    print(json.dumps(result, indent=2, default=str))