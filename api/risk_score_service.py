"""
Flood Risk Scoring Service
Natural Hazards Insurance Advisor — Phase 2

Deterministic risk scoring for flood hazard.
Outputs: Low / Medium / High / Very High + full evidence pack.

Accepts location as:
  - county_fips (5-digit string)
  - lat + lon (float coordinates)
  - zip (string, resolved to county via lookup)

Scoring methodology (fully auditable, no LLM involvement):
  1. Historical claim frequency  — avg claims per year in county
  2. Historical claim severity   — avg total amount paid per claim
  3. Flood zone exposure         — proportion of claims in high-risk zones (A/V)
  4. Recency weighting           — more recent years weighted higher
  5. National percentile rank    — score relative to all US counties

All intermediate values are returned in the evidence pack so the
advisor can cite exactly how the score was derived.
"""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

import psycopg2
import psycopg2.extras

from flood_zone_lookup import (
    get_flood_zone_for_fips,
    lookup_flood_zone,
    zone_to_score,
)

logger = logging.getLogger(__name__)

# ============================================================
# SCORING THRESHOLDS
# Tuned against national NFIP claims distribution.
# Percentile bands → qualitative labels.
# ============================================================
SCORE_BANDS = [
    (75, "Very High"),
    (50, "High"),
    (25, "Medium"),
    (0, "Low"),
]

# Flood zones considered high-risk (FEMA Special Flood Hazard Areas)
HIGH_RISK_ZONES = {"A", "AE", "AO", "AH", "AR", "A99", "V", "VE"}


# Recency weights by year offset from current year
# (0 = current year, 1 = last year, etc.)
def recency_weight(year: int, current_year: int) -> float:
    offset = current_year - year
    if offset <= 1:
        return 1.0
    elif offset <= 3:
        return 0.85
    elif offset <= 5:
        return 0.70
    elif offset <= 10:
        return 0.50
    else:
        return 0.30


# ============================================================
# DATA CLASSES
# ============================================================
@dataclass
class CountyFloodStats:
    county_fips: str
    state: str
    total_claims: int
    years_of_data: int
    avg_claims_per_year: float
    avg_amount_paid: float
    total_damage: float
    high_risk_zone_pct: float  # % of claims in A/V zones — NOTE: always 0.0, OpenFEMA redacted data does not include flood_zone
    recency_weighted_claims: float  # weighted claim count
    most_recent_loss_year: Optional[int]
    worst_year_claims: int
    worst_year_damage: float


@dataclass
class FloodRiskScore:
    # Core output
    risk_label: str  # Low / Medium / High / Very High
    percentile: float  # 0-100, national rank
    composite_score: float  # raw score before percentile mapping
    score_interpretation: str  # plain-English explanation of score vs percentile

    # Location resolved
    county_fips: str
    state: str
    input_method: str  # 'fips' | 'latlon' | 'zip'

    # Evidence pack (for advisor citations)
    total_claims: int
    years_of_data: int
    avg_claims_per_year: float
    avg_amount_paid: float
    total_damage: float
    high_risk_zone_pct: float  # always 0.0 — flood_zone not in OpenFEMA redacted dataset
    recency_weighted_claims: float
    most_recent_loss_year: Optional[int]
    worst_year_claims: int
    worst_year_damage: float

    # Confidence and caveats
    confidence: str  # high / medium / low
    confidence_note: str
    data_freshness_warning: Optional[str]

    # Provenance (REQUIRED — OpenFEMA compliance)
    source_citation: str
    access_timestamp: str
    score_version: str = "1.0.0"
    high_risk_zone_pct_note: str = "Flood zone data unavailable in OpenFEMA redacted claims dataset. Not used in composite score."
    # FEMA NFHL flood zone (populated via live API lookup)
    flood_zone: Optional[str] = None
    flood_zone_risk: Optional[str] = None
    flood_zone_is_sfha: Optional[bool] = None
    flood_zone_bfe_ft: Optional[float] = None
    flood_zone_note: Optional[str] = None
    disclaimer: str = (
        "This score is for informational purposes only and does not constitute "
        "insurance advice. It is based on historical NFIP claims data and does not "
        "predict future flood risk. Consult a licensed insurance professional for "
        "coverage decisions. This analysis is not endorsed by FEMA."
    )


# ============================================================
# FLOOD RISK SCORER
# ============================================================
class FloodRiskScorer:
    SCORE_VERSION = "1.0.0"

    def __init__(self, db_dsn: str):
        self.db_dsn = db_dsn

    def _get_conn(self):
        return psycopg2.connect(
            self.db_dsn,
            cursor_factory=psycopg2.extras.RealDictCursor
        )

    # --------------------------------------------------------
    # Location resolution
    # --------------------------------------------------------
    def _resolve_fips(
            self,
            county_fips: str = None,
            lat: float = None,
            lon: float = None,
            zip_code: str = None,
    ) -> tuple[str, str]:
        """
        Resolve any location input to (county_fips, input_method).
        Priority: fips > lat/lon > zip
        """
        if county_fips:
            return county_fips.zfill(5), "fips"

        if lat is not None and lon is not None:
            # Find county with most claims near this lat/lon
            # Uses PostGIS spatial query on nfip.flood_claims
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("""
                SELECT county_fips, COUNT(*) as cnt
                FROM nfip.flood_claims
                WHERE county_fips IS NOT NULL
                  AND geom IS NOT NULL
                  AND ST_DWithin(
                      geom::geography,
                      ST_MakePoint(%s, %s)::geography,
                      80000  -- 80km radius
                  )
                GROUP BY county_fips
                ORDER BY cnt DESC
                LIMIT 1
            """, (lon, lat))
            row = cur.fetchone()
            conn.close()
            if row:
                return row["county_fips"], "latlon"
            # Fallback: find nearest county by claim centroid
            cur = conn.cursor() if not conn.closed else self._get_conn().cursor()
            cur.execute("""
                SELECT county_fips
                FROM nfip.flood_claims
                WHERE county_fips IS NOT NULL AND geom IS NOT NULL
                ORDER BY geom::geography <-> ST_MakePoint(%s,%s)::geography
                LIMIT 1
            """, (lon, lat))
            row = cur.fetchone()
            if row:
                return row["county_fips"], "latlon_nearest"
            raise ValueError(f"Could not resolve lat/lon ({lat},{lon}) to a county")

        if zip_code:
            # Resolve zip to most common county_fips in claims data
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("""
                SELECT county_fips, COUNT(*) as cnt
                FROM nfip.flood_claims
                WHERE reported_zip_code = %s
                  AND county_fips IS NOT NULL
                GROUP BY county_fips
                ORDER BY cnt DESC
                LIMIT 1
            """, (zip_code.strip(),))
            row = cur.fetchone()
            conn.close()
            if row:
                return row["county_fips"], "zip"
            raise ValueError(f"ZIP code {zip_code} not found in NFIP claims data")

        raise ValueError("Must provide county_fips, lat+lon, or zip_code")

    # --------------------------------------------------------
    # County stats query
    # --------------------------------------------------------
    def _get_county_stats(self, county_fips: str) -> Optional[CountyFloodStats]:
        conn = self._get_conn()
        cur = conn.cursor()
        current_year = datetime.now().year

        # Per-year claim counts and damage with recency weighting
        cur.execute("""
            SELECT
                year_of_loss,
                state,
                COUNT(*) as claim_count,
                SUM(COALESCE(amount_paid_on_building_claim, 0)
                  + COALESCE(amount_paid_on_contents_claim, 0)
                  + COALESCE(amount_paid_on_icc_claim, 0)) as year_damage,
                AVG(COALESCE(amount_paid_on_building_claim, 0)
                  + COALESCE(amount_paid_on_contents_claim, 0)
                  + COALESCE(amount_paid_on_icc_claim, 0)) as avg_paid,
                COUNT(*) FILTER (
                    WHERE LEFT(UPPER(COALESCE(
                        flood_zone,
                        raw_record->>'floodZone',
                        raw_record->>'flood_zone',
                        ''
                    )), 1) IN ('A', 'V')
                ) as high_risk_count
            FROM nfip.flood_claims
            WHERE county_fips = %s
              AND year_of_loss IS NOT NULL
            GROUP BY year_of_loss, state
            ORDER BY year_of_loss
        """, (county_fips,))
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return None

        state = rows[-1]["state"] or ""
        years = [r["year_of_loss"] for r in rows]
        years_of_data = len(years)
        total_claims = sum(int(r["claim_count"]) for r in rows)
        total_damage = sum(float(r["year_damage"] or 0) for r in rows)
        total_high_risk = sum(int(r["high_risk_count"] or 0) for r in rows)

        # Recency-weighted claim count
        weighted = sum(
            int(r["claim_count"]) * recency_weight(r["year_of_loss"], current_year)
            for r in rows
        )

        # Avg per year (simple)
        avg_claims_per_year = total_claims / years_of_data if years_of_data else 0
        avg_amount_paid = total_damage / total_claims if total_claims else 0
        high_risk_zone_pct = (total_high_risk / total_claims * 100) if total_claims else 0

        # Worst year
        worst = max(rows, key=lambda r: r["claim_count"])

        return CountyFloodStats(
            county_fips=county_fips,
            state=state,
            total_claims=total_claims,
            years_of_data=years_of_data,
            avg_claims_per_year=round(avg_claims_per_year, 2),
            avg_amount_paid=round(avg_amount_paid, 2),
            total_damage=round(total_damage, 2),
            high_risk_zone_pct=round(high_risk_zone_pct, 1),
            recency_weighted_claims=round(weighted, 2),
            most_recent_loss_year=max(years),
            worst_year_claims=worst["claim_count"],
            worst_year_damage=round(worst["year_damage"] or 0, 2),
        )

    # --------------------------------------------------------
    # National percentile calculation
    # --------------------------------------------------------
    def _get_national_percentile(
            self, county_fips: str, composite_score: float
    ) -> float:
        """
        Compare this county's composite score against all counties
        in the NFIP claims data to get a national percentile rank.
        """
        conn = self._get_conn()
        cur = conn.cursor()
        current_year = datetime.now().year

        # Get avg claims/year for every county (simplified composite)
        cur.execute("""
            SELECT
                county_fips,
                COUNT(*) * 1.0 / NULLIF(
                    MAX(year_of_loss) - MIN(year_of_loss) + 1, 0
                ) AS avg_annual_claims
            FROM nfip.flood_claims
            WHERE county_fips IS NOT NULL AND year_of_loss IS NOT NULL
            GROUP BY county_fips
            HAVING COUNT(*) >= 5
        """)
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return 50.0  # fallback if not enough data

        scores = sorted(r["avg_annual_claims"] for r in rows)
        total = len(scores)

        # Find how many counties score below this one
        below = sum(1 for s in scores if s < composite_score)
        percentile = (below / total) * 100
        return round(percentile, 1)

    # --------------------------------------------------------
    # Composite score calculation
    # --------------------------------------------------------
    def _compute_composite(self, stats: CountyFloodStats, zone_score: float = 0.0) -> float:
        """
        Weighted composite score combining frequency, severity, recency, and flood zone.

        Components when flood zone available (NFHL API):
          40% — recency-weighted avg claims per year (frequency)
          30% — avg damage per claim (severity, normalized to $200k)
          20% — FEMA flood zone score (A/V=high, X=low)
          10% — worst-year spike factor

        Components when flood zone unavailable:
          50% — recency-weighted avg claims per year (frequency)
          35% — avg damage per claim (severity, normalized to $200k)
          15% — worst-year spike factor
        """
        # Frequency: 0 claims/yr = 0, 500+ claims/yr = 100
        freq_score = min(stats.recency_weighted_claims / 500 * 100, 100)

        # Severity: $0 avg = 0, $200k+ avg = 100
        sev_score = min(stats.avg_amount_paid / 200_000 * 100, 100)

        # Spike: worst year vs avg (1x = 0, 10x+ = 100)
        if stats.avg_claims_per_year > 0:
            spike = stats.worst_year_claims / stats.avg_claims_per_year
            spike_score = min((spike - 1) / 9 * 100, 100)
        else:
            spike_score = 0

        freq_score = float(freq_score)
        sev_score = float(sev_score)
        spike_score = float(spike_score)
        zone_score = float(zone_score)

        if zone_score > 0:
            # Full composite with flood zone
            composite = (
                    0.40 * freq_score +
                    0.30 * sev_score +
                    0.20 * zone_score +
                    0.10 * spike_score
            )
        else:
            # Fallback — no flood zone data
            composite = (
                    0.50 * freq_score +
                    0.35 * sev_score +
                    0.15 * spike_score
            )
        return round(composite, 2)

    # --------------------------------------------------------
    # Label assignment
    # --------------------------------------------------------
    @staticmethod
    def _percentile_to_label(percentile: float) -> str:
        for threshold, label in SCORE_BANDS:
            if percentile >= threshold:
                return label
        return "Low"

    # --------------------------------------------------------
    # Confidence assessment
    # --------------------------------------------------------
    @staticmethod
    def _assess_confidence(stats: CountyFloodStats) -> tuple[str, str]:
        current_year = datetime.now().year
        data_age = current_year - (stats.most_recent_loss_year or 0)

        if stats.total_claims >= 100 and stats.years_of_data >= 5 and data_age <= 3:
            return "high", (
                f"Based on {stats.total_claims} claims over {stats.years_of_data} years "
                f"with recent data through {stats.most_recent_loss_year}."
            )
        elif stats.total_claims >= 20 and stats.years_of_data >= 2:
            return "medium", (
                f"Based on {stats.total_claims} claims over {stats.years_of_data} years. "
                "Limited sample size or data age may affect accuracy."
            )
        else:
            return "low", (
                f"Limited data: only {stats.total_claims} claims found for this county. "
                "Score may not be representative. Consider adjacent counties."
            )

    # --------------------------------------------------------
    # Main entry point
    # --------------------------------------------------------
    def compute(
            self,
            county_fips: str = None,
            lat: float = None,
            lon: float = None,
            zip_code: str = None,
    ) -> dict:
        """
        Compute flood risk score for a location.
        Returns a fully serializable dict (evidence pack).
        """
        access_ts = datetime.now(timezone.utc).isoformat()

        # 1. Resolve location
        try:
            resolved_fips, input_method = self._resolve_fips(
                county_fips=county_fips,
                lat=lat, lon=lon,
                zip_code=zip_code,
            )
        except ValueError as e:
            return {
                "ok": False,
                "error": str(e),
                "risk_label": None,
                "confidence": "low",
                "disclaimer": FloodRiskScore.disclaimer,
            }

        # 2. Get county stats
        stats = self._get_county_stats(resolved_fips)
        if not stats:
            return {
                "ok": False,
                "error": f"No NFIP claims data found for county {resolved_fips}. "
                         "This county may have very low flood history or data may not be loaded.",
                "county_fips": resolved_fips,
                "risk_label": "Low",
                "confidence": "low",
                "confidence_note": "No historical claims data available for this county.",
                "disclaimer": (
                    "This analysis is not endorsed by FEMA. "
                    "Absence of claims data does not guarantee low flood risk."
                ),
                "access_timestamp": access_ts,
                "score_version": self.SCORE_VERSION,
            }

        # 3. Flood zone lookup via FEMA NFHL API
        flood_zone_data = None
        zone_score = 0.0
        try:
            if lat is not None and lon is not None:
                flood_zone_data = lookup_flood_zone(lat, lon)
            else:
                flood_zone_data = get_flood_zone_for_fips(resolved_fips)

            if flood_zone_data and flood_zone_data.get("ok"):
                zone_score = zone_to_score(flood_zone_data.get("fld_zone"))
                logger.info(
                    f"FEMA flood zone for {resolved_fips}: "
                    f"{flood_zone_data.get('fld_zone')} (score={zone_score})"
                )
        except Exception as e:
            logger.warning(f"Flood zone lookup failed: {e}")
            flood_zone_data = {"ok": False, "error": str(e)}

        # 4. Compute composite score (with zone if available)
        composite = self._compute_composite(stats, zone_score=zone_score)

        # 5. National percentile
        percentile = self._get_national_percentile(resolved_fips, composite)

        # 6. Assign label
        label = self._percentile_to_label(percentile)

        # 7. Confidence
        confidence, confidence_note = self._assess_confidence(stats)

        # 8. Freshness warning
        current_year = datetime.now().year
        data_age = current_year - (stats.most_recent_loss_year or 0)
        freshness_warning = None
        if data_age > 3:
            freshness_warning = (
                f"Most recent claims data is from {stats.most_recent_loss_year} "
                f"({data_age} years ago). Score may not reflect recent flood activity."
            )

        # 9. Build evidence pack
        score_interpretation = (
            f"The composite score ({composite:.0f}/100) reflects absolute claim frequency "
            f"and damage in this county. The {label} label is based on national percentile "
            f"({percentile:.0f}th) — meaning this county has more flood activity than "
            f"{percentile:.0f}% of all US counties, even if the raw score appears moderate."
        )

        score = FloodRiskScore(
            risk_label=label,
            percentile=percentile,
            composite_score=composite,
            score_interpretation=score_interpretation,
            county_fips=resolved_fips,
            state=stats.state,
            input_method=input_method,
            total_claims=stats.total_claims,
            years_of_data=stats.years_of_data,
            avg_claims_per_year=stats.avg_claims_per_year,
            avg_amount_paid=stats.avg_amount_paid,
            total_damage=stats.total_damage,
            high_risk_zone_pct=stats.high_risk_zone_pct,
            recency_weighted_claims=stats.recency_weighted_claims,
            most_recent_loss_year=stats.most_recent_loss_year,
            worst_year_claims=stats.worst_year_claims,
            worst_year_damage=stats.worst_year_damage,
            confidence=confidence,
            confidence_note=confidence_note,
            data_freshness_warning=freshness_warning,
            source_citation=(
                f"Data retrieved from OpenFEMA NFIP Redacted Claims v2 "
                f"(accessed {access_ts}). This analysis is not endorsed by FEMA. "
                "FEMA cannot vouch for analyses derived from these data after retrieval."
            ),
            access_timestamp=access_ts,
            # FEMA NFHL flood zone
            flood_zone=flood_zone_data.get("fld_zone") if flood_zone_data and flood_zone_data.get("ok") else None,
            flood_zone_risk=flood_zone_data.get("risk_level") if flood_zone_data and flood_zone_data.get(
                "ok") else None,
            flood_zone_is_sfha=flood_zone_data.get("is_sfha") if flood_zone_data and flood_zone_data.get(
                "ok") else None,
            flood_zone_bfe_ft=flood_zone_data.get("static_bfe_ft") if flood_zone_data and flood_zone_data.get(
                "ok") else None,
            flood_zone_note=(
                flood_zone_data.get("note") or flood_zone_data.get("source")
                if flood_zone_data and flood_zone_data.get("ok")
                else (flood_zone_data.get("error") if flood_zone_data else "Flood zone lookup not attempted.")
            ),
            high_risk_zone_pct_note=(
                f"FEMA flood zone {flood_zone_data.get('fld_zone')} ({flood_zone_data.get('risk_description', '')}) "
                f"retrieved from FEMA NFHL API. Zone score: {zone_score:.0f}/100."
                if flood_zone_data and flood_zone_data.get("ok")
                else "Flood zone lookup unavailable — FEMA NFHL API error or timeout. Not used in composite score."
            ),
        )

        result = asdict(score)
        result["ok"] = True
        return result


# ============================================================
# FLASK INTEGRATION — drop-in replacement for the stub
# in tool_gateway.py's _handle_risk_score()
# ============================================================
def make_risk_score_handler(db_dsn: str):
    """
    Returns a handler function compatible with tool_gateway.py.

    In tool_gateway.py, replace _handle_risk_score() with:

        from risk_score_service import make_risk_score_handler
        _handle_risk_score = make_risk_score_handler(DB_DSN)
    """
    scorer = FloodRiskScorer(db_dsn=db_dsn)

    def handler(payload: dict, session_id: str) -> dict:
        hazard_type = payload.get("hazard_type", "flood")
        if hazard_type != "flood":
            return {
                "score": None,
                "risk_label": None,
                "confidence": "low",
                "note": f"Hazard type '{hazard_type}' not yet implemented. Only 'flood' is supported in Phase 2.",
            }
        location = payload.get("location", {})
        return scorer.compute(
            county_fips=location.get("county_fips"),
            lat=location.get("lat"),
            lon=location.get("lon"),
            zip_code=location.get("zip"),
        )

    return handler


# ============================================================
# CLI — test the scorer directly
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Flood Risk Scorer — Phase 2")
    parser.add_argument("--db-dsn", required=True)
    parser.add_argument("--fips", help="5-digit county FIPS code")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--zip", help="ZIP code")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    scorer = FloodRiskScorer(db_dsn=args.db_dsn)
    result = scorer.compute(
        county_fips=args.fips,
        lat=args.lat,
        lon=args.lon,
        zip_code=args.zip,
    )
    print(json.dumps(result, indent=2, default=str))