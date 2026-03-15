"""
Premium Fairness Benchmarking Service
Natural Hazards Insurance Advisor — Phase 4

Compares a user's flood insurance premium against similar properties
in the same county using NFIP claims data as a proxy for expected loss.

Methodology:
  1. Pull comparable properties from NFIP claims (same flood zone, occupancy type)
  2. Compute expected annual loss for the county/zone cohort
  3. Derive a benchmark premium band using loss ratio assumptions
  4. Compare user's stated premium against the band
  5. Return verdict: Below Market / Fair / Above Market / Significantly Above Market

IMPORTANT LIMITATIONS (always disclosed):
  - NFIP claims data reflects insured losses only, not all properties
  - Private market premiums may differ significantly from NFIP rates
  - Property-specific factors (elevation, construction, mitigation) not captured
  - This is a statistical benchmark, not an actuarial rating
"""

import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

# ============================================================
# PREMIUM BENCHMARKING METHODOLOGY
#
# The NFIP redacted claims file records one row per claim event,
# NOT one row per policy. So "avg loss per claim" (~$62k for Harris Co)
# is the payout when a flood DOES occur — not an annual expected loss.
#
# To estimate annual expected premium we need:
#   expected_annual_loss = avg_claim_payout * claim_frequency_per_year
#
# Claim frequency per year = claims_per_year / estimated_policy_count
# We estimate policy count using NFIP's public community stats:
#   ~1 claim per N policy-years (N varies by risk zone)
#
# National NFIP averages (from NFIP annual reports):
#   - ~5 million policies nationwide
#   - ~40,000-100,000 claims/year nationally in active years
#   - Implies ~1 claim per 50-125 policy-years nationally
#   - High-risk counties (Harris, Orleans) see 1 claim per 5-15 policy-years
#
# We use claims_per_year / CLAIM_RATE_DIVISOR as policy estimate proxy,
# where CLAIM_RATE_DIVISOR reflects expected claim frequency per policy.
# ============================================================
NFIP_CLAIM_RATE_HIGH_RISK  = 8.0   # 1 claim per 8 policy-years (very high risk)
NFIP_CLAIM_RATE_MED_RISK   = 25.0  # 1 claim per 25 policy-years
NFIP_CLAIM_RATE_LOW_RISK   = 75.0  # 1 claim per 75 policy-years
NFIP_ASSUMED_LOSS_RATIO    = 1.0   # NFIP target (subsidized)
PRIVATE_ASSUMED_LOSS_RATIO = 0.65  # Private market target

# Occupancy type codes in NFIP data
OCCUPANCY_LABELS = {
    1: "Single Family Residential",
    2: "2-4 Family Residential",
    3: "All Other Residential",
    4: "Non-Residential",
    6: "Residential (Other)",
}

# Verdict thresholds (ratio of user premium to benchmark midpoint)
VERDICT_BANDS = [
    (0.0,  0.70, "Below Market",              "Your premium appears low relative to comparable properties. Verify your coverage is adequate."),
    (0.70, 0.90, "Slightly Below Market",     "Your premium is moderately below comparable properties."),
    (0.90, 1.15, "Fair",                      "Your premium is within the expected range for comparable properties."),
    (1.15, 1.40, "Slightly Above Market",     "Your premium is moderately above comparable properties. Consider shopping for quotes."),
    (1.40, 1.75, "Above Market",              "Your premium appears high relative to comparable properties. We recommend getting comparison quotes."),
    (1.75, 999,  "Significantly Above Market","Your premium is substantially higher than comparable properties. This warrants immediate review."),
]


@dataclass
class PremiumBenchmark:
    # Verdict
    verdict: str
    verdict_note: str
    ratio_to_benchmark: float       # user_premium / benchmark_midpoint

    # Benchmark band
    benchmark_low: float            # annual premium low estimate
    benchmark_mid: float            # annual premium midpoint estimate
    benchmark_high: float           # annual premium high estimate

    # Cohort stats
    county_fips: str
    state: str
    flood_zone: Optional[str]
    occupancy_type: Optional[int]
    occupancy_label: str
    cohort_size: int                # number of comparable claims records
    cohort_avg_annual_loss: float   # avg annual loss per property in cohort
    cohort_years: int

    # User inputs
    user_premium: float
    coverage_amount: Optional[float]
    building_type: Optional[str]

    # Confidence
    confidence: str
    confidence_note: str

    # Provenance
    source_citation: str
    access_timestamp: str
    methodology_note: str
    disclaimer: str = (
        "This benchmark is for informational purposes only. It is based on "
        "historical NFIP claims data and does not constitute an actuarial rating. "
        "Actual premiums depend on property-specific factors including elevation, "
        "construction type, and coverage options. Consult a licensed insurance "
        "professional or NFIP agent for an accurate quote. "
        "This analysis is not endorsed by FEMA."
    )


class PremiumFairnessService:

    def __init__(self, db_dsn: str):
        self.db_dsn = db_dsn

    def _get_conn(self):
        return psycopg2.connect(
            self.db_dsn,
            cursor_factory=psycopg2.extras.RealDictCursor
        )

    def benchmark(
        self,
        user_premium: float,
        county_fips: str = None,
        zip_code: str = None,
        flood_zone: str = None,
        occupancy_type: int = None,
        coverage_amount: float = None,
        building_type: str = None,
    ) -> dict:
        """
        Benchmark a user's premium against comparable NFIP properties.
        Returns a fully serializable dict.
        """
        access_ts = datetime.now(timezone.utc).isoformat()

        # Resolve county FIPS from ZIP if needed
        if not county_fips and zip_code:
            county_fips = self._zip_to_fips(zip_code)
            if not county_fips:
                return {
                    "ok": False,
                    "error": f"Could not resolve ZIP {zip_code} to county FIPS",
                }

        if not county_fips:
            return {"ok": False, "error": "county_fips or zip_code required"}

        # Pull cohort stats
        cohort = self._get_cohort_stats(
            county_fips=county_fips,
            flood_zone=flood_zone,
            occupancy_type=occupancy_type,
        )

        if not cohort or cohort["cohort_size"] < 5:
            return {
                "ok": False,
                "error": f"Insufficient comparable data for county {county_fips}. "
                         "Need at least 5 comparable claims records.",
                "county_fips": county_fips,
            }

        # Compute benchmark premium band
        #
        # avg_annual_loss from DB = avg payout PER CLAIM EVENT (not per policy-year)
        # We convert: expected_annual_loss_per_policy =
        #   avg_claim_payout * (claims_per_year / estimated_policies)
        #
        # Estimate claim rate based on national percentile:
        # High-risk counties (>=75th pct): 1 claim per ~8 policy-years
        # Medium-risk (25-75th pct): 1 claim per ~25 policy-years
        # Low-risk (<25th pct): 1 claim per ~75 policy-years
        # avg_annual_loss is now already the per-policy expected annual loss
        # computed in _get_cohort_stats using median-year methodology
        expected_annual_loss = cohort["avg_annual_loss"]
        claims_per_year = cohort["cohort_size"] / max(cohort["cohort_years"], 1)

        # Benchmark premium = expected loss / loss ratio
        benchmark_mid = expected_annual_loss / NFIP_ASSUMED_LOSS_RATIO
        benchmark_low = benchmark_mid * 0.5   # lower-risk property in county
        benchmark_high = benchmark_mid * 2.5  # higher-risk property in county

        avg_annual_loss = expected_annual_loss

        # Scale to coverage amount if provided
        # NFIP max building coverage is $250k residential
        if coverage_amount:
            scale = min(coverage_amount / 250_000, 2.0)
            benchmark_low *= scale
            benchmark_mid *= scale
            benchmark_high *= scale

        # Compute ratio and verdict
        ratio = user_premium / benchmark_mid if benchmark_mid > 0 else 1.0

        verdict, verdict_note = "Unknown", ""
        for low, high, v, note in VERDICT_BANDS:
            if low <= ratio < high:
                verdict = v
                verdict_note = note
                break

        # Confidence
        if cohort["cohort_size"] >= 100 and cohort["cohort_years"] >= 5:
            confidence = "high"
            confidence_note = (
                f"Based on {cohort['cohort_size']} comparable properties "
                f"over {cohort['cohort_years']} years."
            )
        elif cohort["cohort_size"] >= 20:
            confidence = "medium"
            confidence_note = (
                f"Based on {cohort['cohort_size']} comparable properties. "
                "Moderate sample size."
            )
        else:
            confidence = "low"
            confidence_note = (
                f"Only {cohort['cohort_size']} comparable properties found. "
                "Results may not be representative."
            )

        result = PremiumBenchmark(
            verdict=verdict,
            verdict_note=verdict_note,
            ratio_to_benchmark=round(ratio, 3),
            benchmark_low=round(benchmark_low, 2),
            benchmark_mid=round(benchmark_mid, 2),
            benchmark_high=round(benchmark_high, 2),
            county_fips=county_fips,
            state=cohort["state"],
            flood_zone=flood_zone,
            occupancy_type=occupancy_type,
            occupancy_label=OCCUPANCY_LABELS.get(occupancy_type, "Unknown"),
            cohort_size=cohort["cohort_size"],
            cohort_avg_annual_loss=round(avg_annual_loss, 2),
            cohort_years=cohort["cohort_years"],
            user_premium=user_premium,
            coverage_amount=coverage_amount,
            building_type=building_type,
            confidence=confidence,
            confidence_note=confidence_note,
            source_citation=(
                f"Data retrieved from OpenFEMA NFIP Redacted Claims v2 "
                f"(accessed {access_ts}). This analysis is not endorsed by FEMA."
            ),
            access_timestamp=access_ts,
            methodology_note=(
                "Benchmark derived from historical NFIP claims data. "
                "Expected annual loss computed from cohort average. "
                f"Benchmark premium = expected loss / {NFIP_ASSUMED_LOSS_RATIO} (NFIP loss ratio assumption). "
                "Private market premiums may differ."
            ),
        )

        r = asdict(result)
        r["ok"] = True
        return r

    def _zip_to_fips(self, zip_code: str) -> Optional[str]:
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

    def _get_cohort_stats(
        self,
        county_fips: str,
        flood_zone: str = None,
        occupancy_type: int = None,
    ) -> Optional[dict]:
        conn = self._get_conn()
        cur = conn.cursor()

        conditions = ["county_fips = %s", "year_of_loss IS NOT NULL"]
        params = [county_fips]

        if flood_zone:
            # Normalize flood zone — A and AE are similar
            zone_group = flood_zone.upper().strip()
            if zone_group.startswith("A"):
                conditions.append("LEFT(UPPER(flood_zone), 1) = 'A'")
            elif zone_group.startswith("V"):
                conditions.append("LEFT(UPPER(flood_zone), 1) = 'V'")
            else:
                conditions.append("UPPER(flood_zone) = %s")
                params.append(zone_group)

        if occupancy_type:
            conditions.append("occupancy_type = %s")
            params.append(occupancy_type)

        where = " AND ".join(conditions)

        # Step 1: aggregate losses by year to get per-year totals
        cur.execute(f"""
            SELECT
                MAX(state) as state,
                COUNT(*) as total_claims,
                COUNT(DISTINCT year_of_loss) as cohort_years,
                SUM(
                    COALESCE(amount_paid_on_building_claim, 0) +
                    COALESCE(amount_paid_on_contents_claim, 0) +
                    COALESCE(amount_paid_on_icc_claim, 0)
                ) as total_loss,
                AVG(
                    COALESCE(amount_paid_on_building_claim, 0) +
                    COALESCE(amount_paid_on_contents_claim, 0) +
                    COALESCE(amount_paid_on_icc_claim, 0)
                ) as avg_loss_per_claim
            FROM nfip.flood_claims
            WHERE {where}
        """, params)

        row = cur.fetchone()

        # Step 2: get per-year claim counts to find median (resistant to Harvey/Katrina spikes)
        cur.execute(f"""
            SELECT
                year_of_loss,
                COUNT(*) as claims_in_year,
                SUM(
                    COALESCE(amount_paid_on_building_claim, 0) +
                    COALESCE(amount_paid_on_contents_claim, 0) +
                    COALESCE(amount_paid_on_icc_claim, 0)
                ) as loss_in_year
            FROM nfip.flood_claims
            WHERE {where}
            GROUP BY year_of_loss
            ORDER BY claims_in_year
        """, params)

        year_rows = cur.fetchall()
        conn.close()

        if not row or not row["total_claims"]:
            return None

        years = max(int(row["cohort_years"] or 1), 1)
        total_claims = int(row["total_claims"])
        total_loss = float(row["total_loss"] or 0)
        avg_loss_per_claim = float(row["avg_loss_per_claim"] or 0)

        # Compute median annual claims (excludes catastrophe-year outliers)
        if year_rows:
            sorted_claims = sorted([int(r["claims_in_year"]) for r in year_rows])
            n = len(sorted_claims)
            if n % 2 == 0:
                median_claims_per_year = (sorted_claims[n//2 - 1] + sorted_claims[n//2]) / 2
            else:
                median_claims_per_year = sorted_claims[n//2]
            # Also compute median annual loss
            sorted_loss = sorted([float(r["loss_in_year"]) for r in year_rows])
            if n % 2 == 0:
                median_loss_per_year = (sorted_loss[n//2 - 1] + sorted_loss[n//2]) / 2
            else:
                median_loss_per_year = sorted_loss[n//2]
        else:
            median_claims_per_year = total_claims / years
            median_loss_per_year = total_loss / years

        # Expected annual loss per policy:
        # = median_loss_per_year / estimated_policy_count
        # Estimate policy count: NFIP publishes ~1 claim per N policy-years
        # Harris County has ~170k NFIP policies, ~1,760 claims/yr avg = 1 per 97 policy-years
        # BUT median year is much lower than mean due to Harvey
        # We use a conservative estimate: median_claims * claim_rate_multiplier
        if median_claims_per_year >= 200:
            claim_rate = NFIP_CLAIM_RATE_HIGH_RISK
        elif median_claims_per_year >= 50:
            claim_rate = NFIP_CLAIM_RATE_MED_RISK
        else:
            claim_rate = NFIP_CLAIM_RATE_LOW_RISK

        estimated_policies = median_claims_per_year * claim_rate
        expected_annual_loss_per_policy = (
            median_loss_per_year / estimated_policies
            if estimated_policies > 0 else 0
        )

        return {
            "state": row["state"] or "",
            "cohort_size": total_claims,
            "cohort_years": years,
            "total_loss": total_loss,
            "avg_annual_loss": float(expected_annual_loss_per_policy),  # per-policy expected annual loss
            "median_claims_per_year": float(median_claims_per_year),
            "median_loss_per_year": float(median_loss_per_year),
            "estimated_policies": float(estimated_policies),
        }


def make_premium_fairness_handler(db_dsn: str):
    """Drop-in handler for tool_gateway.py _handle_premium_fairness()"""
    service = PremiumFairnessService(db_dsn=db_dsn)

    def handler(payload: dict, session_id: str) -> dict:
        location = payload.get("location", {})
        return service.benchmark(
            user_premium=float(payload.get("annual_premium", 0)),
            county_fips=location.get("county_fips"),
            zip_code=location.get("zip"),
            flood_zone=payload.get("flood_zone"),
            occupancy_type=payload.get("occupancy_type"),
            coverage_amount=payload.get("coverage_amount"),
            building_type=payload.get("building_type"),
        )

    return handler


if __name__ == "__main__":
    import argparse, json, logging
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-dsn", required=True)
    parser.add_argument("--premium", type=float, required=True)
    parser.add_argument("--fips")
    parser.add_argument("--zip")
    parser.add_argument("--flood-zone")
    parser.add_argument("--coverage", type=float)
    args = parser.parse_args()

    svc = PremiumFairnessService(db_dsn=args.db_dsn)
    result = svc.benchmark(
        user_premium=args.premium,
        county_fips=args.fips,
        zip_code=args.zip,
        flood_zone=args.flood_zone,
        coverage_amount=args.coverage,
    )
    print(json.dumps(result, indent=2, default=str))