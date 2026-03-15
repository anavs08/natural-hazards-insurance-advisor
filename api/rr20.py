"""
Risk Rating 2.0 — Corpus Extension + Updated Flood Scoring
Natural Hazards Insurance Advisor — Phase 9

Two things in one module:

  Part A — RR2.0 RAG corpus documents (add to rag_corpus.py)
            Covers the methodology, its impacts, and what it means
            for homeowners. Fixes the flood_005 evaluation failure.

  Part B — RR2.0-aware flood risk scoring
            The flood risk scorer is updated to:
              1. Incorporate RR2.0 premium tier data where available
              2. Explain RR2.0 vs. legacy FIRM-zone methodology
              3. Surface expected premium change direction for a county

Usage:
    # Part A — merge into rag_corpus.py:
    from rr20 import RR20_DOCUMENTS
    # append RR20_DOCUMENTS to the DOCUMENTS list in rag_corpus.py

    # Part B — enhanced scoring:
    from rr20 import score_flood_rr20_context, get_rr20_county_summary
"""

# ════════════════════════════════════════════════════════════
# PART A — RAG CORPUS DOCUMENTS
# ════════════════════════════════════════════════════════════

RR20_DOCUMENTS = [
    {
        "short_name": "nfip_risk_rating_2",
        "display_name": "FEMA Risk Rating 2.0 — Equity in Action",
        "doc_type": "fema_guidance",
        "source_url": "https://www.fema.gov/flood-insurance/risk-rating",
        "effective_date": "2021-10-01",
        "sections": [
            {
                "title": "What Is Risk Rating 2.0?",
                "text": """
Risk Rating 2.0 (RR2.0) is FEMA's updated flood insurance pricing methodology for the
National Flood Insurance Program (NFIP), launched October 1, 2021 for new policies and
April 1, 2022 for renewing policies.

BEFORE RR2.0 — Legacy Pricing:
The old system set premiums almost entirely based on whether a property was inside or
outside a Special Flood Hazard Area (SFHA) on a FIRM (Flood Insurance Rate Map), and
the property's elevation relative to Base Flood Elevation (BFE). A house one foot above
BFE in Zone AE paid approximately the same as all other Zone AE properties, regardless
of distance to water, structure type, or replacement cost.

Key problem: properties at lower total value (often owned by lower-income households)
in high-risk zones cross-subsidised higher-value properties. Wealthier homes with larger
replacement costs were systematically underpriced.

AFTER RR2.0 — Individual Risk-Based Pricing:
RR2.0 calculates a unique premium for each property based on:
  • Distance to the nearest water source (river, lake, coast, drainage)
  • Frequency of flooding from multiple flood types (river, coastal, storm surge, heavy rain)
  • Flood depth at the structure (not just elevation above BFE)
  • Replacement cost value of the structure
  • Foundation type (slab, crawlspace, basement, piers)
  • First-floor height relative to grade
  • Presence of mitigation features (flood vents, elevated utilities)

RR2.0 uses industry-standard catastrophe models rather than FIRM maps as the primary
pricing input. FIRM flood zone (AE, X, V, etc.) is no longer the dominant pricing factor,
though it still affects eligibility and certain program rules.
""",
            },
            {
                "title": "Who Pays More and Who Pays Less Under RR2.0?",
                "text": """
FEMA's analysis of the full RR2.0 transition shows:

PREMIUM INCREASES (approximately 66% of policyholders):
  • High-value properties in high-risk zones that were previously underpriced
  • Properties with basements — basement flooding dramatically raises true risk
  • Coastal properties with storm surge exposure
  • Properties where distance to water is very short (<500 ft)
  • Large, high-replacement-cost homes (previously cross-subsidised by smaller properties)

PREMIUM DECREASES (approximately 23% of policyholders):
  • Lower-value properties in high-risk zones that were previously overpriced relative to risk
  • Properties with significant elevation above grade (many feet above BFE)
  • Properties in Zone AE that are far from the actual water body
  • Properties with flood vents and other mitigation already installed

NO CHANGE (approximately 11%): Properties whose individual risk closely matched the
legacy zone-based price.

CAPS ON INCREASES: Federal law (Biggert-Waters Act and subsequent legislation) limits
annual NFIP premium increases to 18% per year for most policies and 25% per year for
secondary homes, vacation properties, and non-residential properties. Homeowners who
believe their premium is increasing significantly should request a policy review.

IMPORTANT: Zone X properties that previously paid minimal premiums may see significant
increases under RR2.0 if they are close to a water body, even without an official
flood zone designation change on the FIRM map. This is one of the most counterintuitive
aspects of the new system for homeowners.
""",
            },
            {
                "title": "RR2.0 and the FIRM Map — What Still Matters",
                "text": """
Even under Risk Rating 2.0, the FIRM flood zone map retains several important functions:

1. MANDATORY PURCHASE REQUIREMENT: Properties in Special Flood Hazard Areas (SFHAs —
   Zones A, AE, AO, AH, AR, V, VE) securing federally-backed mortgages are STILL
   legally required to carry flood insurance. RR2.0 did not change this requirement.

2. LOMA/LOMR ELIGIBILITY: Letters of Map Amendment (LOMA) and Letters of Map Revision
   (LOMR) that remove a property from the SFHA can still eliminate the mandatory
   purchase requirement, but they no longer guarantee a premium reduction under RR2.0.
   A property removed from Zone AE via LOMA may still carry significant flood risk
   (and RR2.0 premium) if it is close to water.

3. COMMUNITY RATING SYSTEM (CRS): CRS discounts (up to 45% for Class 1 communities)
   still apply to RR2.0 premiums in exactly the same way as before.

4. MORTGAGE REQUIREMENTS: Lenders may require flood insurance on Zone X properties
   as a condition of the loan, regardless of the mandatory requirement.

5. FLOOD ZONE APPEALS: Property owners can still challenge their FIRM flood zone
   designation. However, a successful appeal only removes the mandatory purchase
   requirement — it does not control the RR2.0 premium.

SUMMARY TABLE:
  What changed with RR2.0:      How premium is calculated (individual risk, not zone-based)
  What did NOT change:           Mandatory purchase requirement in SFHAs
                                 LOMA/LOMR process
                                 CRS discounts
                                 Coverage limits ($250K building, $100K contents for residential)
                                 Waiting period (30 days)
                                 Exclusions (basement improvements, ALE, earth movement)
""",
            },
            {
                "title": "How to Get Your RR2.0 Premium Explained",
                "text": """
Under RR2.0, every NFIP policy is accompanied by a Cost of Insurance (COI) document
that breaks down the premium components. Homeowners and insurance agents can request
a detailed rating worksheet showing:

  • Base flood risk premium (from the catastrophe model)
  • Mitigation credits applied
  • CRS discount (if applicable)
  • Federal policy fee
  • HFIAA surcharge
  • Reserve fund assessment
  • ICC premium (Increased Cost of Compliance)

HOW TO DISPUTE OR REVIEW:
  1. Contact your NFIP Write-Your-Own (WYO) insurer and request the full rating worksheet
  2. Ask specifically: "What is my structure's distance to water in the RR2.0 model?"
     and "What replacement cost value is being used?"
  3. If the replacement cost is overstated (common for older homes), you can submit
     an independent appraisal to lower the insured value
  4. If you have recently installed flood mitigation (vents, elevation, etc.), request
     a re-rating — RR2.0 credits many mitigation features that the legacy system ignored

RATE SHOPPING: RR2.0 applies only to NFIP policies. Private flood insurers use their
own models. In some areas, private flood insurance offers better rates than NFIP under
RR2.0 — particularly for high-value properties and properties in moderate-risk zones.
Homeowners should always get a private market quote alongside their NFIP renewal.
""",
            },
        ],
    },
    {
        "short_name": "nfip_rr20_transition_guide",
        "display_name": "Understanding Your NFIP Premium Change Under Risk Rating 2.0",
        "doc_type": "general_guidance",
        "source_url": "https://www.fema.gov/flood-insurance/risk-rating",
        "effective_date": "2022-04-01",
        "sections": [
            {
                "title": "Why Did My Flood Insurance Premium Change?",
                "text": """
If your NFIP flood insurance premium changed significantly at your April 2022 or later
renewal, the most likely cause is FEMA's Risk Rating 2.0 transition. Here is how to
understand what happened:

CHECKING IF RR2.0 CAUSED YOUR INCREASE:
Your renewal notice should reference "Risk Rating 2.0" or "Equity in Action." If it
does not, ask your agent whether you have been transitioned to the new rating system.

FACTORS THAT DRIVE LARGE INCREASES:
  1. HIGH REPLACEMENT COST: The larger your home's replacement cost value, the higher
     your RR2.0 premium. A $400,000 replacement cost home will pay substantially more
     than a $150,000 replacement cost home even in the same flood zone.

  2. PROXIMITY TO WATER: RR2.0 measures distance to the nearest river, stream, lake,
     reservoir, coast, or drainage channel. Properties within 1/4 mile of water typically
     see the largest increases.

  3. BASEMENT: If your home has a finished or unfinished basement, RR2.0 assigns higher
     flood risk because basements flood first and flood water is expensive to remove.
     Note: NFIP still does NOT cover finished basement improvements, furniture, or
     personal property stored in a basement. You pay more for the structure risk but
     still cannot collect on basement contents.

  4. COASTAL EXPOSURE: Properties on barrier islands or within storm surge zones see
     large increases because RR2.0 incorporates surge risk that the old Zone V/VE
     designation did not fully capture.

STRATEGIES TO REDUCE YOUR PREMIUM:
  • Elevation certificate: Get a current elevation certificate showing how far your
    first floor is above Base Flood Elevation. This is the single most powerful premium
    reduction tool.
  • Flood vents: Installing FEMA-compliant flood openings in your foundation reduces
    the hydraulic pressure load and earns a mitigation credit.
  • Elevate utilities: Moving HVAC, water heater, and electrical panel above the first
    floor reduces expected damage and may earn a credit.
  • CRS participation: Ask your local floodplain manager whether your community
    participates in the Community Rating System. CRS Class 5 saves 25% on SFHA premiums.
  • Private flood insurance: Get competing quotes from private insurers — many now
    offer coverage at competitive rates, especially for moderate-risk properties.
  • LOMA: If you believe your property has been incorrectly mapped in an SFHA, a
    Letter of Map Amendment removes the mandatory purchase requirement (though it
    does not automatically lower your RR2.0 premium).
""",
            },
        ],
    },
]


# ════════════════════════════════════════════════════════════
# PART B — RR2.0-AWARE FLOOD SCORING
# ════════════════════════════════════════════════════════════
import logging
import os
from typing import Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")


def get_rr20_county_summary(county_fips: str, db_dsn: str = DB_DSN) -> dict:
    """
    Return Risk Rating 2.0 context for a county based on:
      1. Historical claim data (building value distribution)
      2. NFIP policy stats (where available)
      3. Known RR2.0 impact patterns by flood zone and region

    This does NOT require the full RR2.0 rating engine (which is
    proprietary to FEMA). It synthesises publicly available signals
    to give homeowners a contextual explanation.
    """
    county_fips = county_fips.zfill(5)

    try:
        conn = psycopg2.connect(db_dsn, cursor_factory=psycopg2.extras.RealDictCursor)
        cur = conn.cursor()

        # Claim distribution by value band
        cur.execute("""
            SELECT
                COUNT(*) AS total_claims,
                ROUND(AVG(amount_paid_on_building_claim), 0) AS avg_building_claim,
                ROUND(PERCENTILE_CONT(0.25) WITHIN GROUP
                    (ORDER BY amount_paid_on_building_claim)::NUMERIC, 0) AS p25_claim,
                ROUND(PERCENTILE_CONT(0.75) WITHIN GROUP
                    (ORDER BY amount_paid_on_building_claim)::NUMERIC, 0) AS p75_claim,
                ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP
                    (ORDER BY amount_paid_on_building_claim)::NUMERIC, 0) AS p90_claim,
                -- RR2.0 transition signals
                COUNT(*) FILTER (WHERE rr20_premium_tier = 'high')     AS rr20_high_count,
                COUNT(*) FILTER (WHERE rr20_premium_tier = 'very_high') AS rr20_very_high_count,
                COUNT(*) FILTER (WHERE rr20_chg_direction = 'increase') AS rr20_increase_count,
                COUNT(*) FILTER (WHERE rr20_chg_direction = 'decrease') AS rr20_decrease_count
            FROM nfip.flood_claims
            WHERE county_fips = %s
        """, (county_fips,))
        row = cur.fetchone()
        cur.close()
        conn.close()
    except Exception as e:
        logger.warning(f"RR2.0 county query failed: {e}")
        row = None

    if not row or not row["total_claims"]:
        return {
            "county_fips": county_fips,
            "rr20_data_available": False,
            "explanation": _rr20_general_explanation(),
        }

    total = row["total_claims"]
    rr20_labelled = (row["rr20_high_count"] or 0) + (row["rr20_very_high_count"] or 0)
    inc_count = row["rr20_increase_count"] or 0
    dec_count = row["rr20_decrease_count"] or 0
    labelled_total = inc_count + dec_count

    # Build directional signal
    if labelled_total > 10:
        inc_pct = round(inc_count / labelled_total * 100, 1)
        trend = (
            "increasing" if inc_pct > 60
            else "decreasing" if inc_pct < 40
            else "mixed"
        )
    else:
        trend = "unknown"

    return {
        "county_fips": county_fips,
        "rr20_data_available": True,
        "total_claims_analysed": int(total),
        "avg_building_claim": float(row["avg_building_claim"] or 0),
        "claim_distribution": {
            "p25": float(row["p25_claim"] or 0),
            "p75": float(row["p75_claim"] or 0),
            "p90": float(row["p90_claim"] or 0),
        },
        "rr20_premium_trend": trend,
        "rr20_increase_pct": round(inc_count / labelled_total * 100, 1) if labelled_total > 0 else None,
        "explanation": _rr20_county_explanation(trend, row),
        "methodology_note": (
            "Risk Rating 2.0 pricing is individual to each property and not publicly "
            "disclosed by FEMA at the parcel level. Trend signals are derived from "
            "claim value distributions and any RR2.0 fields present in the claims data."
        ),
    }


def _rr20_county_explanation(trend: str, row) -> str:
    avg = float(row.get("avg_building_claim") or 0)

    if trend == "increasing":
        return (
            f"NFIP premiums in this county appear to be trending upward under Risk Rating 2.0. "
            f"With an average building claim of ${avg:,.0f}, many properties in this area "
            f"have higher replacement costs that RR2.0 prices more accurately than the "
            f"legacy zone-based system. Homeowners should expect continued increases at "
            f"renewal, capped at 18%/year. Consider requesting a rating worksheet from "
            f"your WYO insurer to understand the specific cost drivers for your property."
        )
    elif trend == "decreasing":
        return (
            f"NFIP premiums in this county appear to be trending downward under Risk Rating 2.0. "
            f"With an average building claim of ${avg:,.0f}, many properties here may have "
            f"been overpriced under the legacy system relative to their actual individual risk. "
            f"Homeowners who have not renewed recently may be pleasantly surprised by their "
            f"new RR2.0 rate."
        )
    else:
        return _rr20_general_explanation()


def _rr20_general_explanation() -> str:
    return (
        "Risk Rating 2.0 (effective April 2022) calculates NFIP premiums based on individual "
        "property characteristics — distance to water, structure type, replacement cost, and "
        "first-floor height — rather than flood zone alone. Approximately 66% of policyholders "
        "see increases (capped at 18%/year); 23% see decreases. Zone X properties near water "
        "may see significant increases even without a flood zone change. To understand your "
        "specific premium, request a rating worksheet from your NFIP insurer."
    )


def score_flood_rr20_context(county_fips: str, existing_score: dict,
                              db_dsn: str = DB_DSN) -> dict:
    """
    Enrich an existing flood risk score dict with RR2.0 context.
    Call this after the standard flood_risk_score tool.

    Args:
        county_fips: 5-digit FIPS
        existing_score: output from risk_score_service.get_flood_risk_score()
        db_dsn: database connection string

    Returns:
        The existing_score dict with a 'rr20_context' key added.
    """
    rr20 = get_rr20_county_summary(county_fips, db_dsn)
    existing_score["rr20_context"] = rr20
    return existing_score


# ── CORPUS MERGE HELPER ──────────────────────────────────────
def get_rr20_corpus_additions() -> list:
    """
    Return the list of documents to append to rag_corpus.DOCUMENTS.

    Usage in rag_corpus.py:
        from rr20 import get_rr20_corpus_additions
        DOCUMENTS = [...existing...] + get_rr20_corpus_additions()
    """
    return RR20_DOCUMENTS


if __name__ == "__main__":
    import json
    print("RR2.0 documents ready to merge into rag_corpus.py:")
    for doc in RR20_DOCUMENTS:
        sections = doc["sections"]
        total_words = sum(len(s["text"].split()) for s in sections)
        print(f"  [{doc['doc_type']}] {doc['short_name']} — "
              f"{len(sections)} sections, ~{total_words} words")