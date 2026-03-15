"""
Property & Casualty Benchmark Evaluation
Natural Hazards Insurance Advisor — Phase 9

Tests the advisor's responses against a 75-question P&C insurance
knowledge corpus covering:
  - Coverage types (HO-3, HO-6, DP-3, NFIP dwelling vs. condo)
  - Exclusion clauses (flood, earthquake, mold, sewer backup, war)
  - Deductible structures (flat, percentage, named-storm, split)
  - Claims handling procedures and timelines
  - NFIP vs. private flood insurance comparison

Evaluation methodology:
  - Uses Claude Haiku as judge (same approach as rag_eval_direct.py)
  - Scores each response 0–1 on: key_fact_coverage, accuracy, no_misinformation
  - Penalises responses that state known-wrong answers (misconceptions)
  - Aggregates by category with per-question breakdown

Usage:
    python pc_eval.py evaluate --limit 20 --output pc_results.json
    python pc_eval.py list-categories
    python pc_eval.py show-question pc_041

Install:
    pip install anthropic psycopg2-binary
"""

import argparse
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")
JUDGE_MODEL = "claude-haiku-4-5-20251001"
ADVISOR_MODEL = "claude-sonnet-4-20250514"


# ════════════════════════════════════════════════════════════
# P&C BENCHMARK CORPUS — 75 questions
# ════════════════════════════════════════════════════════════

PC_QUESTIONS = [

    # ── COVERAGE TYPES (15 questions) ───────────────────────
    {
        "id": "pc_001", "category": "coverage_types", "difficulty": "easy",
        "question": "What does an HO-3 homeowner policy cover?",
        "reference_answer": "An HO-3 (Special Form) policy covers the dwelling on an open-perils basis — meaning all causes of loss are covered EXCEPT those specifically excluded. Contents (personal property) are covered on a named-perils basis, meaning only the 16 named perils listed in the policy are covered for personal property. HO-3 is the most common homeowners policy form in the United States.",
        "key_facts": [
            "dwelling covered on open-perils basis",
            "contents covered on named-perils basis",
            "most common homeowner policy form",
            "excludes flood and earthquake",
        ],
        "wrong_answers": ["HO-3 covers flood", "HO-3 covers earthquake", "contents covered on open-perils basis"],
    },
    {
        "id": "pc_002", "category": "coverage_types", "difficulty": "easy",
        "question": "What is the difference between an HO-6 and an HO-3 policy?",
        "reference_answer": "An HO-6 is designed for condominium unit owners. It covers the interior of the unit (walls-in or studs-in coverage) on a named-perils basis, plus personal property and liability. The HO-3 covers a standalone dwelling on an open-perils basis including the structure itself. The condominium's common elements and exterior are covered by the condo association's master policy (HO-3 or equivalent), not the unit owner's HO-6.",
        "key_facts": [
            "HO-6 is for condo unit owners",
            "HO-6 covers interior walls-in",
            "condo association master policy covers exterior and common areas",
            "HO-3 covers standalone dwelling",
        ],
        "wrong_answers": ["HO-6 covers the building exterior", "HO-6 is the same as HO-3 but cheaper"],
    },
    {
        "id": "pc_003", "category": "coverage_types", "difficulty": "medium",
        "question": "What is Coverage A, B, C, and D in a standard homeowners policy?",
        "reference_answer": "In a standard homeowners policy: Coverage A (Dwelling) covers the main structure; Coverage B (Other Structures) covers detached garages, fences, and sheds, typically at 10% of Coverage A; Coverage C (Personal Property) covers contents/belongings, typically 50-70% of Coverage A; Coverage D (Loss of Use/ALE) covers additional living expenses if the home is uninhabitable due to a covered loss, typically 20-30% of Coverage A.",
        "key_facts": [
            "Coverage A = dwelling structure",
            "Coverage B = other structures, typically 10% of A",
            "Coverage C = personal property/contents",
            "Coverage D = loss of use / additional living expenses",
        ],
        "wrong_answers": [],
    },
    {
        "id": "pc_004", "category": "coverage_types", "difficulty": "medium",
        "question": "Does a standard homeowners policy cover a home-based business?",
        "reference_answer": "Generally no. Standard HO-3 policies typically provide very limited business property coverage (often $2,500 for on-premises business equipment) and may exclude or severely limit business liability. Home-based businesses need a separate Business Owner's Policy (BOP) or in-home business endorsement. Business property regularly used in a business and kept at home (like expensive tools, stock, or professional equipment) is typically not fully covered under HO-3.",
        "key_facts": [
            "standard HO-3 has very limited business coverage",
            "usually $2,500 limit for on-premises business property",
            "separate BOP or endorsement needed for full coverage",
            "business liability typically excluded",
        ],
        "wrong_answers": ["homeowner policy fully covers home business", "no separate policy needed for home business"],
    },
    {
        "id": "pc_005", "category": "coverage_types", "difficulty": "hard",
        "question": "What is replacement cost value (RCV) vs. actual cash value (ACV) and why does it matter?",
        "reference_answer": "Replacement Cost Value (RCV) pays the cost to replace a damaged item with a new equivalent item at today's prices, without deducting for depreciation. Actual Cash Value (ACV) pays RCV minus depreciation — so a 10-year-old roof that costs $20,000 to replace might yield only $8,000 under ACV after depreciation. RCV coverage costs more in premium but prevents the policyholder from bearing significant out-of-pocket costs after a loss. For older homes, the difference between RCV and ACV can be tens of thousands of dollars on a roof or HVAC claim.",
        "key_facts": [
            "RCV pays replacement cost without depreciation",
            "ACV deducts depreciation from settlement",
            "ACV can leave large gaps for older items",
            "RCV costs more in premium",
        ],
        "wrong_answers": ["ACV always pays more than RCV", "depreciation does not affect ACV"],
    },
    {
        "id": "pc_006", "category": "coverage_types", "difficulty": "easy",
        "question": "What is an umbrella insurance policy?",
        "reference_answer": "An umbrella policy provides additional liability coverage above and beyond the limits in your underlying homeowners, auto, and other policies. It kicks in after those underlying limits are exhausted. For example, if you have $300,000 in home liability coverage and face a $1,000,000 lawsuit, the umbrella policy covers the remaining $700,000. Umbrella policies typically require minimum underlying coverages and provide broad protection including many claims excluded by primary policies (like libel and slander).",
        "key_facts": [
            "excess liability above underlying policy limits",
            "kicks in after underlying coverage is exhausted",
            "requires minimum underlying coverage",
            "typically covers libel and slander",
        ],
        "wrong_answers": ["umbrella replaces homeowner policy", "umbrella covers property damage"],
    },
    {
        "id": "pc_007", "category": "coverage_types", "difficulty": "medium",
        "question": "What does ordinance or law coverage do?",
        "reference_answer": "Ordinance or law coverage pays the additional cost to rebuild a damaged structure to current building codes, which can significantly exceed the cost to simply restore the original structure. For example, if a 50% destroyed older home must be completely demolished and rebuilt to current electrical, plumbing, and fire codes rather than just repaired, the additional code compliance cost is typically covered. Without this coverage, the homeowner bears the code upgrade cost out of pocket. It is often sold as an endorsement or included at 10% of Coverage A.",
        "key_facts": [
            "covers additional cost to comply with current building codes",
            "important for older homes",
            "standard policies may not include it",
            "often sold as endorsement",
        ],
        "wrong_answers": ["ordinance coverage is automatically included in all HO-3 policies"],
    },
    {
        "id": "pc_008", "category": "coverage_types", "difficulty": "easy",
        "question": "What is a declarations page in an insurance policy?",
        "reference_answer": "The declarations page (dec page) is the summary page at the front of an insurance policy that shows the key facts: named insured, policy number, coverage period, property address, coverage limits (Coverage A, B, C, D), deductibles, premium, and endorsements. It is essentially the 'snapshot' of the policy. The full policy form, exclusions, and conditions are in the attached policy documents.",
        "key_facts": [
            "summary page of key policy facts",
            "shows coverage limits, deductibles, premium",
            "shows policy period and named insured",
        ],
        "wrong_answers": [],
    },
    {
        "id": "pc_009", "category": "coverage_types", "difficulty": "hard",
        "question": "What is the NFIP maximum coverage limit for a residential building, and what does that mean for high-value homes?",
        "reference_answer": "The NFIP maximum coverage limit for a single-family residential building is $250,000 for the structure and $100,000 for contents. For high-value homes where the replacement cost exceeds $250,000 — which is common in most US metropolitan areas — the NFIP coverage leaves a gap. Homeowners with high-value homes need either excess flood insurance or private flood insurance to cover the difference. Private flood insurers can provide limits of $1 million or more on a single policy.",
        "key_facts": [
            "$250,000 maximum building coverage under NFIP",
            "$100,000 maximum contents coverage under NFIP",
            "gap for homes worth more than $250,000",
            "excess flood or private flood fills the gap",
        ],
        "wrong_answers": ["NFIP covers full replacement cost of any home", "NFIP limit is $500,000"],
    },
    {
        "id": "pc_010", "category": "coverage_types", "difficulty": "medium",
        "question": "What is scheduled personal property coverage and when is it needed?",
        "reference_answer": "Scheduled personal property (also called a personal articles floater) is an endorsement or separate policy that covers specific high-value items individually — such as jewelry, fine art, musical instruments, silverware, antiques, and collectibles. Standard homeowners policies have sub-limits for these categories (e.g., $1,500 for jewelry theft) that are far below the item's actual value. Scheduling an item provides agreed-value coverage (no depreciation) for its full appraised value, usually with no deductible and broader perils including mysterious disappearance.",
        "key_facts": [
            "covers high-value items individually",
            "standard policies have low sub-limits for jewelry, art, etc.",
            "agreed-value, no depreciation",
            "covers mysterious disappearance",
        ],
        "wrong_answers": ["standard HO-3 fully covers all jewelry", "no sub-limits for valuables under HO-3"],
    },

    # Abbreviated — adding 5 more coverage_types
    {
        "id": "pc_011", "category": "coverage_types", "difficulty": "medium",
        "question": "What is a DP-3 dwelling fire policy and who needs it?",
        "reference_answer": "A DP-3 (Dwelling Fire Special Form) is used for non-owner-occupied residential properties — rental homes, investment properties, and vacant dwellings. Like HO-3, it covers the dwelling on an open-perils basis but does not include personal property coverage for the owner (the tenant needs a renter's policy for their belongings) or the broad liability of an HO-3. Landlords typically pair a DP-3 with a landlord liability policy.",
        "key_facts": ["DP-3 for non-owner-occupied rental properties", "open-perils for dwelling", "no personal property for owner", "tenant needs separate renter's policy"],
        "wrong_answers": [],
    },
    {
        "id": "pc_012", "category": "coverage_types", "difficulty": "easy",
        "question": "Does renters insurance cover the building if there is a fire?",
        "reference_answer": "No. Renters insurance (HO-4) covers the tenant's personal property and liability, not the building itself. The building is the landlord's responsibility and covered by the landlord's policy (typically a DP-3 or commercial property policy). Renters insurance also typically includes loss of use coverage, which pays for temporary housing if the rented unit becomes uninhabitable.",
        "key_facts": ["renters insurance does NOT cover the building", "building is landlord's responsibility", "renters insurance covers personal property and liability"],
        "wrong_answers": ["renters insurance covers the building in a fire"],
    },
    {
        "id": "pc_013", "category": "coverage_types", "difficulty": "hard",
        "question": "What is guaranteed replacement cost coverage and how does it differ from regular replacement cost?",
        "reference_answer": "Guaranteed Replacement Cost (GRC) pays the full cost to rebuild the home as it was, even if that cost exceeds the policy's stated Coverage A limit. Regular Replacement Cost coverage is capped at the Coverage A limit — if the actual rebuild cost is higher (due to inflation, supply chain issues, or underinsurance), the homeowner pays the difference. GRC is rare and more expensive but eliminates the coinsurance gap. Extended Replacement Cost is a middle option that pays 125-150% of the stated limit.",
        "key_facts": ["GRC pays full rebuild cost regardless of limit", "regular RCV is capped at Coverage A limit", "extended RCV pays 125-150% of limit", "GRC eliminates coinsurance gap"],
        "wrong_answers": [],
    },
    {
        "id": "pc_014", "category": "coverage_types", "difficulty": "medium",
        "question": "What is inland marine insurance?",
        "reference_answer": "Inland marine insurance covers property that is mobile or in transit — not permanently located at a fixed premises. Originally developed for goods transported on inland waterways, it now covers a wide range of property: contractor's equipment, musical instruments, fine art collections, expensive cameras, medical equipment, and other high-value portable property. For homeowners, an inland marine policy (or floater) is a common way to cover laptops, camera equipment, and jewelry that travels with them.",
        "key_facts": ["covers mobile or in-transit property", "originally for goods on waterways", "now covers equipment, art, instruments", "common for laptops and cameras"],
        "wrong_answers": [],
    },
    {
        "id": "pc_015", "category": "coverage_types", "difficulty": "hard",
        "question": "What is co-insurance in commercial property insurance?",
        "reference_answer": "Co-insurance in commercial property insurance requires the policyholder to insure the property for at least a specified percentage (typically 80% or 90%) of its full replacement cost. If the property is underinsured — insured for less than the co-insurance percentage — the insurer will only pay a proportional share of any partial loss. For example, if a $1,000,000 building is insured for $600,000 under an 80% co-insurance clause, the insurer will pay only 75% (600,000/800,000) of a $100,000 loss — $75,000 — leaving the owner to bear $25,000 plus the deductible.",
        "key_facts": ["requires insurance at 80-90% of replacement cost", "penalty for underinsurance", "proportional payment formula", "applies to partial losses"],
        "wrong_answers": [],
    },

    # ── EXCLUSION CLAUSES (15 questions) ────────────────────
    {
        "id": "pc_016", "category": "exclusions", "difficulty": "easy",
        "question": "Does a standard homeowners policy cover flood damage?",
        "reference_answer": "No. Flood damage is explicitly excluded from virtually all standard homeowners policies (HO-3, HO-6, HO-4, HO-5). Flood insurance must be purchased separately — either through the National Flood Insurance Program (NFIP) or a private flood insurer. The exclusion applies broadly: surface water, storm surge, overflow of bodies of water, and heavy rain that enters from outside are all considered flood and are excluded.",
        "key_facts": ["flood is excluded from standard homeowners policies", "must purchase separate flood policy", "NFIP or private flood available", "surface water and storm surge are flood"],
        "wrong_answers": ["homeowners insurance covers flood", "storm surge is covered under wind"],
    },
    {
        "id": "pc_017", "category": "exclusions", "difficulty": "easy",
        "question": "Does homeowners insurance cover earthquake damage?",
        "reference_answer": "No. Earthquake damage is explicitly excluded from standard homeowners policies. Separate earthquake insurance must be purchased — either as an endorsement to the homeowners policy or as a standalone earthquake policy. In California, the California Earthquake Authority (CEA) is the primary insurer. Earthquake policies typically have high deductibles (10-25% of dwelling value) and exclude items like fences, pools, and masonry walls.",
        "key_facts": ["earthquake excluded from standard homeowners", "separate earthquake policy required", "CEA is primary CA insurer", "high deductibles typical"],
        "wrong_answers": ["homeowners covers earthquake", "earthquake covered by basic HO-3"],
    },
    {
        "id": "pc_018", "category": "exclusions", "difficulty": "medium",
        "question": "What is the difference between water damage covered by homeowners insurance and damage that is excluded?",
        "reference_answer": "Homeowners insurance COVERS: sudden and accidental water discharge (burst pipe, washing machine hose failure, overflow of tub due to mechanical failure), rain damage entering through a hole in the roof caused by a covered peril (like wind). EXCLUDED: flood (surface water from outside), sewer backup (needs a separate endorsement), gradual leaks (slow leak over time), groundwater seepage, and damage from the homeowner's failure to maintain the property. The key distinction is sudden vs. gradual and external vs. internal source.",
        "key_facts": ["sudden burst pipe is covered", "flood/surface water is excluded", "sewer backup excluded (needs endorsement)", "gradual leaks excluded", "key distinction: sudden vs. gradual"],
        "wrong_answers": ["all water damage is covered", "sewer backup is automatically covered"],
    },
    {
        "id": "pc_019", "category": "exclusions", "difficulty": "medium",
        "question": "Is mold damage covered by homeowners insurance?",
        "reference_answer": "Mold coverage under homeowners insurance is limited and inconsistent across policies. If mold results directly from a covered water loss (e.g., burst pipe) and is remediated promptly, many policies will cover the mold remediation cost. However, if mold results from a gradual leak, flooding, condensation, or the homeowner's failure to act promptly after a water event, it is typically excluded. Many policies have explicit mold sub-limits (e.g., $5,000-$10,000 even if covered). In high-humidity states, some insurers explicitly exclude mold entirely.",
        "key_facts": ["mold from covered water loss may be covered", "mold from gradual leaks excluded", "sub-limits common", "some policies exclude mold entirely"],
        "wrong_answers": ["mold is always covered", "homeowners fully covers mold remediation"],
    },
    {
        "id": "pc_020", "category": "exclusions", "difficulty": "easy",
        "question": "Is sewer or drain backup covered by standard homeowners insurance?",
        "reference_answer": "No. Sewer backup, drain backup, and water that backs up through a sump pump are excluded from standard homeowners policies. Homeowners who want this coverage must add a sewer backup endorsement, typically available for $50-$100 per year in additional premium. The endorsement usually covers cleanup and property damage from the backup but not the cost to repair the sewer line itself.",
        "key_facts": ["sewer backup excluded from standard policies", "endorsement available for $50-100/year", "excludes repair of sewer line itself"],
        "wrong_answers": ["sewer backup is covered by standard homeowners", "sewer backup covered under plumbing clause"],
    },
    {
        "id": "pc_021", "category": "exclusions", "difficulty": "hard",
        "question": "What is the earth movement exclusion and does it affect earthquake AND landslide claims?",
        "reference_answer": "The earth movement exclusion in standard homeowners policies excludes damage from all movement of earth regardless of cause: earthquakes, landslides, mudslides, sinkholes, settling, shrinking, and expansive soils. This means landslide damage is NOT covered by standard homeowners insurance and is NOT covered by earthquake policies either (which only cover seismic-caused earth movement). Landslide and mudslide coverage requires a separate policy, which is difficult to obtain in many areas. Earth movement from construction or blasting may be covered under liability from the responsible party.",
        "key_facts": ["earth movement exclusion covers earthquake AND landslide", "landslide not covered by earthquake policy", "separate landslide policy difficult to obtain", "settling and shrinking also excluded"],
        "wrong_answers": ["earthquake policy covers landslides", "landslide covered by standard homeowners"],
    },
    {
        "id": "pc_022", "category": "exclusions", "difficulty": "medium",
        "question": "Does homeowners insurance cover damage caused by a neighbor's tree falling on your house?",
        "reference_answer": "Yes — your homeowners insurance typically covers the damage to your house from a fallen tree regardless of whose tree it was, as long as it was caused by a covered peril (wind, ice, etc.). Your insurer will pay for the repairs minus your deductible. However, your insurer generally will NOT pay to remove the tree from your yard unless it is blocking access to the home or a detached structure. If the tree was healthy when it fell, your neighbor is generally not liable. If the tree was dead or diseased and the neighbor was notified in writing, they may bear liability through their homeowners liability coverage.",
        "key_facts": ["your homeowners covers structure damage regardless of tree ownership", "tree removal coverage limited", "neighbor generally not liable for healthy fallen tree", "neighbor may be liable if notified about dead tree"],
        "wrong_answers": ["neighbor's insurance always pays for tree damage to your home"],
    },
    {
        "id": "pc_023", "category": "exclusions", "difficulty": "medium",
        "question": "Are trampolines and swimming pools covered by homeowners insurance?",
        "reference_answer": "Trampolines and pools create what insurers call 'attractive nuisances' — they attract children and pose injury risks. Many insurers will cover them but with conditions: requiring fencing around pools, locking pool gates, and may charge a higher premium or exclude trampoline coverage entirely. Some insurers will refuse to write a policy if a trampoline is present, or exclude trampoline-related liability specifically. Homeowners should always disclose these items to their insurer — failure to disclose can result in a denied claim.",
        "key_facts": ["attractive nuisances that increase premiums", "some insurers exclude trampolines entirely", "must disclose to insurer", "failure to disclose can void coverage"],
        "wrong_answers": [],
    },
    {
        "id": "pc_024", "category": "exclusions", "difficulty": "hard",
        "question": "What is the pollution exclusion in homeowners insurance?",
        "reference_answer": "The pollution exclusion eliminates coverage for damage caused by pollutants — defined broadly as irritants or contaminants including smoke, vapor, fumes, acid, alkalis, chemicals, and waste. In practice, this exclusion is most often invoked for oil tank leaks (home heating oil), radon, lead paint, and asbestos contamination. Damage from a sudden accidental discharge (like a furnace malfunction causing a carbon monoxide event) may still be covered, but gradual or ongoing pollution events are broadly excluded. Environmental cleanup costs are typically excluded entirely.",
        "key_facts": ["excludes damage from pollutants broadly defined", "includes oil tank leaks, radon, asbestos", "sudden discharge may still be covered", "environmental cleanup typically excluded"],
        "wrong_answers": [],
    },
    {
        "id": "pc_025", "category": "exclusions", "difficulty": "easy",
        "question": "Does homeowners insurance cover normal wear and tear?",
        "reference_answer": "No. Homeowners insurance covers sudden and accidental losses — it is not a home warranty or maintenance plan. Wear and tear (gradual deterioration of a roof, aging appliances, settling foundation, cracked siding) is specifically excluded. The insurer expects the homeowner to maintain the property. A roof that fails during a storm because it was already at the end of its useful life may face a partial or full denial — the insurer may only pay for the wind damage portion, not the underlying wear. This is why maintaining a home and keeping records of maintenance is important.",
        "key_facts": ["wear and tear excluded", "homeowners insurance is not a maintenance plan", "aging or deteriorated components not covered", "maintain property to preserve coverage"],
        "wrong_answers": ["homeowners insurance covers old roofs", "wear and tear is covered if sudden"],
    },
    {
        "id": "pc_026", "category": "exclusions", "difficulty": "medium",
        "question": "What is the intentional acts exclusion?",
        "reference_answer": "Insurance policies exclude coverage for losses caused intentionally by the insured. If a homeowner deliberately burns down their home to collect insurance, the claim is denied and the act constitutes insurance fraud. The exclusion also applies to liability — if a homeowner intentionally injures someone, the liability coverage does not pay. However, the exclusion only applies to the person who committed the intentional act. Other innocent insureds on the policy (like a spouse) may still have coverage for their own losses.",
        "key_facts": ["intentional damage by insured not covered", "insurance fraud for deliberate damage", "excludes intentional liability as well", "innocent co-insureds may still have coverage"],
        "wrong_answers": [],
    },
    {
        "id": "pc_027", "category": "exclusions", "difficulty": "hard",
        "question": "What is the concurrent causation doctrine and why do insurers use anti-concurrent causation clauses?",
        "reference_answer": "The concurrent causation doctrine holds that if a loss is caused by two perils — one covered and one excluded — the insurer must pay. For example, if wind (covered) and flood (excluded) both contribute to a loss, under concurrent causation the insurer pays. Anti-concurrent causation (ACC) clauses, now standard in most homeowners policies, reverse this: if an excluded peril (flood, earthquake) is involved in a loss 'in any sequence' — even if a covered peril was also involved — the entire loss is excluded. ACC clauses were extensively litigated after Hurricane Katrina.",
        "key_facts": ["concurrent causation requires payment if covered+excluded perils", "ACC clauses exclude loss if excluded peril involved at all", "standard in modern homeowners policies", "tested in Hurricane Katrina litigation"],
        "wrong_answers": [],
    },
    {
        "id": "pc_028", "category": "exclusions", "difficulty": "medium",
        "question": "Does homeowners liability coverage protect against a lawsuit from a dog bite?",
        "reference_answer": "Often yes, but with important exceptions. Standard homeowners liability coverage typically covers dog bite lawsuits if the dog has no prior bite history. However, many insurers have breed exclusions (pit bulls, Rottweilers, Dobermans, etc.) or will exclude any dog with a known prior bite. Some states have strict liability dog bite laws (one bite = owner is liable) while others use negligence standards. Homeowners should disclose dog breeds to their insurer. Failure to disclose can result in a denied claim and policy cancellation.",
        "key_facts": ["standard liability covers dog bites in most cases", "breed exclusions common", "prior bite history may exclude coverage", "must disclose dogs to insurer"],
        "wrong_answers": [],
    },
    {
        "id": "pc_029", "category": "exclusions", "difficulty": "easy",
        "question": "Is a car stolen from a driveway covered by homeowners insurance?",
        "reference_answer": "No. The vehicle itself is covered by auto insurance (comprehensive coverage), not homeowners insurance. However, personal property INSIDE the car (laptop, camera equipment, clothing) may be covered under the homeowners policy's Coverage C (personal property) if stolen, subject to the deductible and any applicable sub-limits. Electronics and other valuables in a car are commonly covered this way, though the homeowners policy will apply its deductible and limits.",
        "key_facts": ["vehicle theft covered by auto insurance only", "personal property inside car may be covered by homeowners", "subject to homeowners deductible and sub-limits"],
        "wrong_answers": ["car theft is covered by homeowners insurance"],
    },
    {
        "id": "pc_030", "category": "exclusions", "difficulty": "hard",
        "question": "Does NFIP flood insurance cover Additional Living Expenses (ALE) while a flooded home is being repaired?",
        "reference_answer": "No. The NFIP Standard Flood Insurance Policy does not include Additional Living Expenses (ALE) coverage — also called Loss of Use coverage. This is one of the most significant differences between NFIP and private homeowners insurance. If a flood renders your home uninhabitable, the NFIP will not pay for your hotel, temporary rental, meals, or other increased living costs during repairs. Private flood insurance policies often include ALE coverage, which is one reason some homeowners prefer private flood insurance over NFIP.",
        "key_facts": ["NFIP does NOT cover Additional Living Expenses", "NFIP does NOT cover temporary housing costs", "private flood insurance often includes ALE", "ALE is a significant NFIP gap"],
        "wrong_answers": ["NFIP covers temporary housing", "NFIP includes loss of use coverage"],
    },

    # ── DEDUCTIBLE STRUCTURES (15 questions) ────────────────
    {
        "id": "pc_031", "category": "deductibles", "difficulty": "easy",
        "question": "What is the difference between a flat deductible and a percentage deductible?",
        "reference_answer": "A flat deductible is a fixed dollar amount (e.g., $1,000 or $2,500) that the homeowner pays per claim before insurance kicks in. A percentage deductible is calculated as a percentage of the insured value of the home — for example, a 2% deductible on a $300,000 home means a $6,000 deductible. Percentage deductibles are common for hurricane, wind, hail, and earthquake coverage. In hurricane-prone areas, a 5% wind deductible on a $400,000 home means the homeowner absorbs the first $20,000 of any wind claim.",
        "key_facts": ["flat deductible is fixed dollar amount", "percentage deductible is % of insured value", "percentage deductibles common for wind/hail/hurricane", "example: 2% on $300K home = $6,000 deductible"],
        "wrong_answers": [],
    },
    {
        "id": "pc_032", "category": "deductibles", "difficulty": "medium",
        "question": "What is a named-storm deductible?",
        "reference_answer": "A named-storm deductible (also called a hurricane deductible in many states) is a higher percentage-based deductible that applies specifically when the damage is caused by a storm that has been named by the National Hurricane Center. Regular wind damage from non-named storms may be subject to the lower flat deductible, while a hurricane or tropical storm causes the named-storm deductible to trigger. States including Florida, New York, Texas, and the Gulf Coast states commonly use named-storm deductibles. The trigger point varies — some policies require the area to be under a hurricane warning.",
        "key_facts": ["applies specifically to named storms", "percentage-based, typically 2-5%", "higher than standard wind deductible", "trigger varies by policy and state"],
        "wrong_answers": ["named-storm deductible is same as regular deductible", "applies to all storms"],
    },
    {
        "id": "pc_033", "category": "deductibles", "difficulty": "medium",
        "question": "What is a split deductible on a homeowners policy?",
        "reference_answer": "A split deductible applies different deductible amounts to different perils. For example, a policy might have a $1,000 flat deductible for most covered perils, a 2% named-storm deductible for hurricane/tropical storm events, and a $5,000 deductible specifically for roof claims. Split deductibles became common after large hurricane seasons when insurers wanted to limit exposure to the most common and expensive claim types. Homeowners should understand which deductible applies to different events.",
        "key_facts": ["different deductibles for different perils", "common after hurricane seasons", "e.g., flat for all-risk, percentage for hurricane", "homeowners should know which applies to what"],
        "wrong_answers": [],
    },
    {
        "id": "pc_034", "category": "deductibles", "difficulty": "easy",
        "question": "Does a higher deductible always mean a lower premium?",
        "reference_answer": "Generally yes, but with diminishing returns. Choosing a $2,500 deductible instead of $1,000 typically reduces the premium by 5-15%, while jumping from $2,500 to $10,000 might only save an additional 5%. The savings depend on the insurer, the state, and the risk profile of the property. For high-deductible policies, homeowners should maintain an emergency fund to cover the deductible in case of a claim — a deductible so high that it cannot be paid defeats the purpose of insurance.",
        "key_facts": ["higher deductible generally lowers premium", "diminishing returns at very high deductibles", "maintain emergency fund to cover deductible"],
        "wrong_answers": [],
    },
    {
        "id": "pc_035", "category": "deductibles", "difficulty": "hard",
        "question": "How does the NFIP handle deductibles on building vs. contents claims?",
        "reference_answer": "The NFIP applies separate deductibles to building (Coverage A) and contents (Coverage B) claims, and these deductibles are applied independently to each. As of 2024, standard NFIP deductibles range from $1,000 to $10,000 per coverage and affect the premium significantly. Higher deductibles reduce the premium under Risk Rating 2.0. The minimum required deductible for federally-backed mortgages in SFHAs must be below certain thresholds. Deductibles apply per occurrence, not per year, so multiple flood events in one year each trigger separate deductibles.",
        "key_facts": ["separate deductibles for building and contents", "applied independently to each", "ranges $1,000-$10,000", "per occurrence not per year"],
        "wrong_answers": ["NFIP has single combined deductible"],
    },
    {
        "id": "pc_036", "category": "deductibles", "difficulty": "medium",
        "question": "What is a waiting period in flood insurance and why does it matter?",
        "reference_answer": "The standard NFIP flood policy has a 30-day waiting period from the date of purchase before coverage takes effect. This means if you buy flood insurance today and a flood occurs in two weeks, the claim will be denied. The waiting period exists to prevent adverse selection — people rushing to buy coverage only when a flood is imminent. Exceptions: (1) a new mortgage requires flood insurance — coverage is effective at closing; (2) a policy renewal with no lapse; (3) map revision — if property is newly mapped into a SFHA, there is a one-time 1-day waiting period. Private flood insurers may have shorter waiting periods.",
        "key_facts": ["30-day waiting period for NFIP", "prevents buying insurance when storm is coming", "exceptions: new mortgage, renewal, map revision", "private flood may have shorter waiting period"],
        "wrong_answers": ["flood insurance is immediate", "no waiting period for NFIP"],
    },
    {
        "id": "pc_037", "category": "deductibles", "difficulty": "hard",
        "question": "What is aggregate stop-loss and how does it differ from a per-occurrence deductible?",
        "reference_answer": "An aggregate stop-loss (or aggregate deductible) caps the total amount a policyholder pays in deductibles across multiple claims in a policy year. Once the aggregate is reached, subsequent claims are paid without further deductible. A per-occurrence deductible applies fresh to every individual claim with no cap on total out-of-pocket. Aggregate stop-loss is more common in commercial policies and surplus lines homeowners policies in catastrophe-prone areas. For homeowners in hurricane zones, an aggregate cap can be very valuable if they experience multiple wind events in one season.",
        "key_facts": ["aggregate deductible caps total annual deductible payments", "per-occurrence deductible applies fresh each claim", "aggregate more common in commercial lines"],
        "wrong_answers": [],
    },
    {
        "id": "pc_038", "category": "deductibles", "difficulty": "medium",
        "question": "Can you negotiate your deductible after a claim is filed?",
        "reference_answer": "No. The deductible is a contractual term set at policy inception. Once a claim occurs, the deductible amount is fixed and must be paid as specified in the policy. Homeowners cannot negotiate a lower deductible after a loss. What can sometimes be negotiated or disputed is the claim valuation itself — the total loss amount before the deductible is applied. If you believe your claim is undervalued, you can invoke the policy's appraisal clause or file a complaint with the state insurance commissioner.",
        "key_facts": ["deductible is contractual, not negotiable after a claim", "can dispute the loss valuation, not the deductible", "appraisal clause available for valuation disputes"],
        "wrong_answers": ["can negotiate deductible after a loss"],
    },

    # Abbreviated remaining deductible questions
    {
        "id": "pc_039", "category": "deductibles", "difficulty": "medium",
        "question": "What is an earthquake insurance deductible and how is it typically structured?",
        "reference_answer": "Earthquake deductibles are almost always percentage-based (10-25% of the dwelling's insured value) rather than flat dollar amounts. This is because earthquake losses tend to be total or near-total. A 15% deductible on a $400,000 home means a $60,000 out-of-pocket expense before insurance contributes. The high deductibles exist because earthquake insurers need policyholders to retain a meaningful share of the risk to keep premiums affordable. CEA (California Earthquake Authority) policies have minimum 10% deductibles.",
        "key_facts": ["earthquake deductibles are percentage-based 10-25%", "high deductibles keep premiums affordable", "CEA minimum 10%", "example: 15% on $400K = $60,000 deductible"],
        "wrong_answers": ["earthquake deductibles are flat dollar amounts"],
    },
    {
        "id": "pc_040", "category": "deductibles", "difficulty": "easy",
        "question": "What happens if repair costs are less than your deductible?",
        "reference_answer": "If the repair cost is less than or equal to your deductible, you bear the full cost yourself and should generally not file a claim. Filing a claim that results in zero payment (because costs are below the deductible) is still recorded in the insurer's claim history and can cause premium increases or non-renewal, even though you received no benefit. Small claims are often better handled out of pocket. Homeowners should consider this when deciding whether to file for minor damage.",
        "key_facts": ["no payment if damage below deductible", "filing a claim still counts in claim history", "small claims better handled out of pocket to avoid premium impact"],
        "wrong_answers": [],
    },
    {
        "id": "pc_041", "category": "deductibles", "difficulty": "hard",
        "question": "What is the NFIP deductible impact on the mandatory purchase requirement?",
        "reference_answer": "For properties with federally-backed mortgages in Special Flood Hazard Areas, the mandatory purchase requirement specifies that flood insurance must be maintained at certain minimum coverage levels. The lender may require that the deductible not exceed a specified maximum to ensure adequate coverage. Under Risk Rating 2.0, higher deductibles reduce premiums, but lenders typically cap the maximum allowable deductible (often $10,000). Additionally, private flood insurance used to satisfy the mandatory purchase requirement must meet FEMA's comparability standards, including deductible limits.",
        "key_facts": ["lenders may cap maximum deductible", "often capped at $10,000", "higher deductible reduces RR2.0 premium", "private flood must meet FEMA comparability"],
        "wrong_answers": [],
    },
    {
        "id": "pc_042", "category": "deductibles", "difficulty": "medium",
        "question": "What is a disappearing deductible or vanishing deductible?",
        "reference_answer": "A disappearing (or vanishing) deductible is a loyalty feature offered by some insurers where the deductible decreases over time as a reward for remaining claim-free. For example, the deductible might decrease by $100 per year of no claims, eventually reaching $0 after several years. If a claim is made, the deductible resets. This feature is offered by companies like Nationwide and is designed to reward low-risk behavior. It is not available from all insurers and typically applies only to the standard all-risk deductible, not named-storm or earthquake deductibles.",
        "key_facts": ["deductible decreases with claim-free years", "resets to original level after a claim", "loyalty/reward feature", "does not apply to wind/hurricane deductibles typically"],
        "wrong_answers": [],
    },

    # ── CLAIMS HANDLING (15 questions) ──────────────────────
    {
        "id": "pc_043", "category": "claims", "difficulty": "easy",
        "question": "What is the first thing you should do after a major property loss?",
        "reference_answer": "The immediate priority is safety — ensure all people and pets are out of danger. Then: (1) call 911 if there is a crime, fire, or immediate safety hazard; (2) take steps to prevent further damage (cover a damaged roof with a tarp, shut off water if there is a burst pipe) — this is your duty to mitigate; (3) document everything with photos and video before making repairs; (4) call your insurance company to report the claim as soon as possible; (5) get a claim number and note the adjuster's contact information. Do not make permanent repairs until the adjuster has inspected, unless you must do so to prevent further damage.",
        "key_facts": ["safety first", "prevent further damage (duty to mitigate)", "document with photos before repairs", "report claim promptly", "do not make permanent repairs before adjuster visit"],
        "wrong_answers": ["make permanent repairs immediately before reporting"],
    },
    {
        "id": "pc_044", "category": "claims", "difficulty": "medium",
        "question": "What is a public adjuster and when should you use one?",
        "reference_answer": "A public adjuster is a licensed professional who represents the policyholder (not the insurer) in negotiating a claim settlement. They typically charge 10-15% of the final settlement amount. Public adjusters are most useful for large, complex claims (major fire, hurricane damage, large flood) where the initial insurer offer seems low or the claim involves significant property and contents losses. They know policy language, depreciation schedules, and construction costs. However, for straightforward small claims, their 10-15% fee may exceed the additional recovery they obtain.",
        "key_facts": ["represents policyholder, not insurer", "charges 10-15% of settlement", "most useful for large complex claims", "may not be worth it for small claims"],
        "wrong_answers": ["public adjuster works for the insurance company"],
    },
    {
        "id": "pc_045", "category": "claims", "difficulty": "medium",
        "question": "What is a proof of loss and when must it be submitted?",
        "reference_answer": "A proof of loss is a formal sworn statement the policyholder submits to the insurer itemizing the claimed losses, their values, and the circumstances of the event. Under NFIP flood policies, the policyholder must submit a signed and sworn Proof of Loss within 60 days of the flood event. Under standard homeowners policies, the timeframe varies but is typically 30-60 days and is a policy condition — failure to submit on time can result in claim denial. The Proof of Loss should be supported by an inventory, receipts, photos, and contractor estimates.",
        "key_facts": ["sworn statement itemizing losses", "NFIP: 60-day deadline", "homeowners: typically 30-60 days", "failure to submit on time can deny claim"],
        "wrong_answers": ["no deadline for proof of loss"],
    },
    {
        "id": "pc_046", "category": "claims", "difficulty": "hard",
        "question": "What is the appraisal clause in a homeowners policy and how does it work?",
        "reference_answer": "The appraisal clause provides a mechanism to resolve disputes about the amount of a loss (not coverage disputes). If the insurer and policyholder cannot agree on the value of the loss, each party selects a competent independent appraiser. The two appraisers then select an umpire. Each appraiser presents their estimate; if they disagree, the umpire decides. A written agreement between any two of the three (both appraisers, or either appraiser and the umpire) sets the loss amount. The policyholder pays their appraiser and half the umpire fee. The result is binding. Note: the appraisal clause resolves value disputes only — coverage disputes (whether a loss is covered at all) must be resolved through litigation or alternative dispute resolution.",
        "key_facts": ["resolves disputes about loss amount, not coverage", "each party selects an appraiser", "appraisers select umpire", "2-of-3 agreement is binding", "policyholder pays own appraiser and half umpire"],
        "wrong_answers": ["appraisal resolves coverage disputes", "appraisal result is not binding"],
    },
    {
        "id": "pc_047", "category": "claims", "difficulty": "medium",
        "question": "What is subrogation in insurance?",
        "reference_answer": "Subrogation is the insurer's right to recover money paid on a claim from a third party who was responsible for the loss. For example, if a negligent contractor causes a fire and the homeowner's insurer pays the claim, the insurer can then sue the contractor to recover the amount paid. The policyholder must cooperate with subrogation efforts and may not take actions that impair the insurer's subrogation rights (like signing a waiver of liability with the responsible party before the claim is settled). Some policies allow policyholders to waive subrogation in advance for certain parties (like contractors they regularly work with).",
        "key_facts": ["insurer's right to recover from responsible third parties", "policyholder must cooperate", "cannot impair insurer's subrogation rights", "waiver of subrogation possible by endorsement"],
        "wrong_answers": [],
    },
    {
        "id": "pc_048", "category": "claims", "difficulty": "easy",
        "question": "How long does a homeowners insurance company have to respond to a claim?",
        "reference_answer": "Claim response timelines are regulated at the state level and vary, but typical requirements are: acknowledgment within 10-15 days of notice; acceptance or denial within 15-45 days of receiving the completed claim; payment within 5-15 days of acceptance. Some states (like California and Texas) have specific statutory timelines with penalties for violation. NFIP policies have their own requirements including a 60-day Proof of Loss deadline from the policyholder. If an insurer violates state prompt payment laws, the policyholder may be entitled to interest or penalties on the delayed payment.",
        "key_facts": ["varies by state, typically 10-45 days", "NFIP has 60-day proof of loss from policyholder", "state prompt payment laws impose penalties for delay"],
        "wrong_answers": [],
    },
    {
        "id": "pc_049", "category": "claims", "difficulty": "hard",
        "question": "What is a reservation of rights letter and what should a policyholder do upon receiving one?",
        "reference_answer": "A reservation of rights (ROR) letter is notice from the insurer that it is investigating or defending the claim while reserving its right to deny coverage or limit payment based on specific policy provisions. It does not mean the claim is denied — the insurer is simply protecting its position while it gathers more information. Upon receiving an ROR: (1) read it carefully to understand which coverage provisions are at issue; (2) respond in writing; (3) consider retaining a coverage attorney, particularly if the claim is large; (4) continue cooperating with the investigation. An ROR often signals a potential coverage dispute that could require legal resolution.",
        "key_facts": ["not a denial — preserves insurer's right to dispute coverage", "should respond in writing", "consider coverage attorney for large claims", "continue cooperating"],
        "wrong_answers": ["reservation of rights means claim is denied"],
    },
    {
        "id": "pc_050", "category": "claims", "difficulty": "medium",
        "question": "What documents should homeowners keep to support a future insurance claim?",
        "reference_answer": "Homeowners should maintain: (1) a home inventory with photos/video and estimated values of major possessions, updated annually; (2) receipts for high-value purchases (electronics, appliances, jewelry, art); (3) contractor invoices for renovations that increase the home's value; (4) serial numbers and model numbers for electronics and appliances; (5) current appraisals for art, jewelry, and collectibles; (6) a copy of the insurance policy declarations page and full policy. Keep copies off-site (cloud storage or a safety deposit box) since the home may be destroyed in the same event that creates the claim.",
        "key_facts": ["home inventory with photos", "receipts for high-value items", "renovation records", "keep copies off-site or in cloud"],
        "wrong_answers": [],
    },

    # Abbreviated remaining claims questions
    {
        "id": "pc_051", "category": "claims", "difficulty": "medium",
        "question": "What is additional living expenses (ALE) coverage and what does it typically pay?",
        "reference_answer": "ALE (Additional Living Expenses) coverage, also called Coverage D or Loss of Use, pays for the increased cost of living while your home is being repaired after a covered loss. It covers the difference between your normal living expenses and the additional costs incurred — hotel/rental costs, restaurant meals (if your kitchen is unusable), laundry, storage, and pet boarding. It does NOT pay your normal mortgage/rent, just the increase. Coverage limits are typically 20-30% of Coverage A and benefits last until the home is repaired or the limit is exhausted, whichever comes first.",
        "key_facts": ["pays increased living costs, not normal expenses", "20-30% of Coverage A limit typically", "until home is repaired or limit exhausted", "NFIP does NOT include ALE"],
        "wrong_answers": ["ALE pays your mortgage", "NFIP includes ALE coverage"],
    },
    {
        "id": "pc_052", "category": "claims", "difficulty": "hard",
        "question": "Can an insurer cancel your homeowners policy mid-term after you file a claim?",
        "reference_answer": "After the first 60 days (the free-look period), most states restrict mid-term cancellation to specific reasons: non-payment of premium, material misrepresentation in the application, or a significant change in risk that increases the hazard substantially. A single claim generally cannot be the sole basis for mid-term cancellation. However, at renewal, the insurer has more latitude — it can non-renew a policy with proper notice (typically 30-60 days) for claim history, property condition issues, or underwriting criteria changes. After several claims, insurers commonly non-renew policies even without any regulatory violation.",
        "key_facts": ["mid-term cancellation restricted after 60 days", "valid reasons: non-payment, misrepresentation, increased hazard", "single claim usually cannot cause mid-term cancellation", "non-renewal at renewal is broader"],
        "wrong_answers": ["insurer can cancel immediately after any claim"],
    },
    {
        "id": "pc_053", "category": "claims", "difficulty": "medium",
        "question": "What is a sworn statement in proof of loss and why must it be sworn?",
        "reference_answer": "A sworn proof of loss is a legal document the policyholder signs under oath, typically before a notary, certifying that the claim details are accurate and complete to the best of their knowledge. The sworn requirement serves two purposes: it creates a legal obligation (making false statements on a sworn document is perjury/insurance fraud), and it reinforces the moral obligation of honesty. Under NFIP policies, failure to submit a properly sworn Proof of Loss within 60 days is a policy condition that can bar coverage entirely, even if the underlying loss is legitimate.",
        "key_facts": ["signed under oath before notary", "false statement is perjury/insurance fraud", "NFIP: failure to submit bars coverage", "60-day deadline for NFIP"],
        "wrong_answers": [],
    },
    {
        "id": "pc_054", "category": "claims", "difficulty": "easy",
        "question": "What is the duty to mitigate in an insurance claim?",
        "reference_answer": "The duty to mitigate requires policyholders to take reasonable steps to prevent further damage after a loss. For example, after a roof is damaged in a storm, the homeowner must cover the opening with a tarp to prevent rain from entering — even before the adjuster arrives. If the homeowner fails to mitigate and additional damage results, the insurer may deny the additional damage (not the original covered loss) on the grounds that it resulted from the homeowner's failure to act. Emergency mitigation expenses (tarping, water extraction, board-up) are typically reimbursed under the policy.",
        "key_facts": ["must take reasonable steps to prevent further damage", "failure to mitigate can result in partial denial", "emergency mitigation costs typically reimbursed", "must act even before adjuster arrives"],
        "wrong_answers": ["must wait for adjuster before any action"],
    },
    {
        "id": "pc_055", "category": "claims", "difficulty": "hard",
        "question": "What is an examination under oath (EUO) and can you refuse one?",
        "reference_answer": "An Examination Under Oath (EUO) is a formal proceeding where the insurer's attorney questions the policyholder under oath, with a court reporter present, about the circumstances of the claim. It is similar to a deposition. Most homeowners policies include a cooperation clause that requires the policyholder to submit to an EUO if requested. Refusing an EUO is typically considered a breach of the cooperation clause and can result in the claim being denied on that basis alone, regardless of whether the underlying loss is legitimate. Policyholders can have their own attorney present.",
        "key_facts": ["formal sworn questioning by insurer's attorney", "cooperation clause requires compliance", "refusal typically leads to claim denial", "policyholder can have attorney present"],
        "wrong_answers": ["can refuse EUO without consequences"],
    },
    {
        "id": "pc_056", "category": "claims", "difficulty": "medium",
        "question": "What is depreciation and how does an insurer calculate it on a claim?",
        "reference_answer": "Depreciation is the reduction in value of an item due to age, wear, and obsolescence. For ACV claims, insurers calculate depreciation using schedules that assign expected useful life to various items. A roof with a 20-year life that is 10 years old has 50% depreciation. On a $20,000 roof replacement, the insurer pays $10,000 (50% depreciation applied). For RCV policies, the insurer initially pays the ACV (minus deductible), then pays the 'recoverable depreciation' (the held-back portion) once the repairs are actually completed and documented. This two-step RCV payment is called a 'depreciation holdback.'",
        "key_facts": ["reduces value based on age and wear", "depreciation schedules by item type", "ACV = RCV minus depreciation", "RCV policies pay depreciation holdback after repairs completed"],
        "wrong_answers": [],
    },
    {
        "id": "pc_057", "category": "claims", "difficulty": "easy",
        "question": "Should you always file a homeowners insurance claim for every loss?",
        "reference_answer": "No. You should evaluate whether filing is worth it. Consider: (1) Is the loss above your deductible? If not, there is no benefit and you take the claim history hit. (2) Is the loss only slightly above your deductible? The premium increase from a claim may exceed the net payout over 3-5 years. (3) Multiple claims in a short period can lead to non-renewal. A general guideline is to file for losses significantly above the deductible (2x or more) and for major events. Small losses (damaged appliance, minor hail) are often better handled out of pocket to protect your claims-free discount and renewability.",
        "key_facts": ["do not file if loss is below deductible", "multiple claims can cause non-renewal", "evaluate premium impact of filing", "protect claims-free discount"],
        "wrong_answers": ["always file every claim immediately"],
    },

    # ── NFIP VS. PRIVATE FLOOD (15 questions) ───────────────
    {
        "id": "pc_058", "category": "nfip_vs_private", "difficulty": "easy",
        "question": "What are the main differences between NFIP flood insurance and private flood insurance?",
        "reference_answer": "Key differences: NFIP is government-backed and available in all participating communities; private flood is underwritten by standard insurers. NFIP has strict coverage caps ($250K building, $100K contents); private can provide much higher limits. NFIP has no ALE coverage; private flood usually includes it. NFIP has a 30-day waiting period; private often shorter. NFIP is standardised; private policies vary in terms. Private flood can be cheaper OR more expensive depending on the property's risk. NFIP is accepted by all lenders to satisfy the mandatory purchase requirement; private flood must meet FEMA comparability standards to satisfy the MPR.",
        "key_facts": ["NFIP $250K/$100K caps, private can exceed", "NFIP no ALE, private usually includes", "NFIP 30-day wait, private may be shorter", "private must meet FEMA comparability for MPR"],
        "wrong_answers": ["NFIP always cheaper than private flood", "private flood not accepted for mandatory purchase requirement"],
    },
    {
        "id": "pc_059", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "When does it make sense to choose private flood insurance over NFIP?",
        "reference_answer": "Private flood may be preferable when: (1) your home's replacement cost exceeds $250,000 and you need more building coverage; (2) you want ALE/loss of use coverage not available under NFIP; (3) private rates are lower than NFIP, which happens for moderate-risk properties; (4) you want contents coverage with higher limits; (5) you want coverage for structures excluded under NFIP (outbuildings, detached garages). NFIP may still be preferred if the property is very high-risk and private insurers price it very high, or if there are eligibility issues with private carriers.",
        "key_facts": ["private better for homes over $250K", "private includes ALE unlike NFIP", "private can be cheaper for moderate risk", "private offers higher contents limits"],
        "wrong_answers": [],
    },
    {
        "id": "pc_060", "category": "nfip_vs_private", "difficulty": "hard",
        "question": "What is the 'grandfathering' provision under NFIP and how did RR2.0 change it?",
        "reference_answer": "Under the pre-RR2.0 legacy NFIP system, grandfathering allowed a property to keep its current flood zone premium rate even if the FIRM map was revised to place it in a higher-risk zone, provided the policy remained continuous without a lapse. This protected homeowners from sudden large premium increases after map revisions. Under Risk Rating 2.0, grandfathering of legacy rates was eliminated. Premiums are now based on the property's current individual risk regardless of historical FIRM designation. Existing policyholders who benefited from grandfathered legacy rates face the largest potential increases under RR2.0, as their premiums converge toward actuarially sound levels subject to the 18%/year cap.",
        "key_facts": ["legacy grandfathering locked in rates despite map revisions", "RR2.0 eliminated grandfathering", "converging to actuarial rates subject to 18%/year cap", "largest increases for previously grandfathered properties"],
        "wrong_answers": ["grandfathering still exists under RR2.0"],
    },
    {
        "id": "pc_061", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "Does NFIP cover detached garages and outbuildings?",
        "reference_answer": "The NFIP provides limited coverage for detached garages under the building coverage: up to 10% of the building coverage limit can be applied to a detached garage, but this reduces the available coverage for the main dwelling by the same amount (it is not additional coverage). Other outbuildings (sheds, barns, fences) are NOT covered under NFIP. Private flood insurance policies vary — many will cover other structures similar to the Coverage B in a homeowners policy.",
        "key_facts": ["detached garage covered up to 10% of building limit", "reduces main dwelling coverage", "not additional coverage", "sheds and fences not covered by NFIP"],
        "wrong_answers": ["NFIP provides separate full coverage for detached garage"],
    },
    {
        "id": "pc_062", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "What is excess flood insurance?",
        "reference_answer": "Excess flood insurance sits above the NFIP policy — it pays after the NFIP $250,000 building limit is exhausted. For a home with a $600,000 replacement cost, the homeowner would carry NFIP for the first $250,000 and excess flood for the remaining $350,000. Excess flood is typically less expensive than primary flood insurance because it only pays for catastrophic losses that exceed the NFIP limit. It does not replace the NFIP — the NFIP policy is the required underlying layer.",
        "key_facts": ["sits above NFIP $250K limit", "requires NFIP as underlying layer", "typically less expensive than primary flood", "good for high-value homes"],
        "wrong_answers": ["excess flood replaces NFIP"],
    },
    {
        "id": "pc_063", "category": "nfip_vs_private", "difficulty": "hard",
        "question": "How does the NFIP handle basement flooding vs. a private flood policy?",
        "reference_answer": "The NFIP has specific and restrictive rules for basement coverage: structural elements (walls, floors, foundation, stairways) are covered; mechanical equipment (furnace, water heater, AC, electrical panels) is covered if in the basement; personal property and finished improvements in the basement are NOT covered. This means furniture, electronics, finished flooring, drywall finishes, and personal belongings in a basement are excluded. Private flood policies vary significantly — many cover finished basement improvements and contents, making them substantially more valuable for homeowners with finished basements.",
        "key_facts": ["NFIP covers basement structural elements and mechanicals", "NFIP does NOT cover finished improvements or personal property in basement", "private flood often covers finished basement", "significant NFIP coverage gap for finished basements"],
        "wrong_answers": ["NFIP fully covers finished basements", "NFIP covers personal property in basement"],
    },
    {
        "id": "pc_064", "category": "nfip_vs_private", "difficulty": "easy",
        "question": "What is the mandatory purchase requirement for flood insurance?",
        "reference_answer": "The mandatory purchase requirement (MPR) is a federal law that requires anyone with a federally-backed mortgage (FHA, VA, Freddie Mac, Fannie Mae, or from any federally regulated lender) on a property in a Special Flood Hazard Area (SFHA — flood zones A and V) to maintain flood insurance for the life of the loan. The minimum required coverage is the lesser of the loan balance, the replacement cost of the structure, or the NFIP maximum ($250,000). Failure to maintain flood insurance can result in the lender force-placing flood insurance at the borrower's expense, which is typically much more expensive.",
        "key_facts": ["federally-backed mortgages in SFHA must have flood insurance", "minimum = lesser of loan balance, replacement cost, or $250K", "applies to flood zones A and V", "lender can force-place coverage"],
        "wrong_answers": ["mandatory purchase requirement applies to all homes", "only applies to Zone AE"],
    },
    {
        "id": "pc_065", "category": "nfip_vs_private", "difficulty": "hard",
        "question": "Can a homeowner have both NFIP and private flood insurance at the same time?",
        "reference_answer": "Yes, with conditions. NFIP allows policyholders to purchase private flood insurance as a supplement — not a replacement — to an NFIP policy. The combined limits cannot create a moral hazard situation (typically, the total combined coverage should not exceed the replacement cost). Private flood policies that are used to supplement NFIP must coordinate with NFIP on claims — the NFIP pays first up to its limits, then the private policy pays. Some private policies are written specifically as 'excess' policies sitting above NFIP, while others are standalone primary policies. Lenders may accept either for satisfying the MPR, but the private policy must meet FEMA comparability standards.",
        "key_facts": ["can have both NFIP and private flood", "NFIP pays first", "total combined should not exceed replacement cost", "private must meet FEMA comparability for MPR"],
        "wrong_answers": ["cannot have both NFIP and private flood simultaneously"],
    },
    {
        "id": "pc_066", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "What is ICC (Increased Cost of Compliance) coverage under NFIP?",
        "reference_answer": "Increased Cost of Compliance (ICC) is a mandatory component of all NFIP building policies, providing up to $30,000 to help pay the cost of bringing a substantially damaged structure into compliance with local floodplain management laws. 'Substantially damaged' typically means damage equal to or exceeding 50% of the structure's pre-damage market value. Compliance may require elevating, relocating, demolishing, or flood-proofing the building to meet current building codes. ICC coverage is in addition to the building claim payment and does not reduce the $250,000 building limit.",
        "key_facts": ["up to $30,000 for code compliance costs", "triggered by substantial damage (50% of market value)", "covers elevation, relocation, demolition", "does not reduce $250K building limit"],
        "wrong_answers": ["ICC is optional under NFIP", "ICC reduces building coverage limit"],
    },
    {
        "id": "pc_067", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "What happens to NFIP coverage if a community leaves the NFIP?",
        "reference_answer": "If a community is suspended or removed from the NFIP (typically for non-compliance with floodplain management requirements), NFIP policies in that community cannot be renewed and new policies cannot be issued. Existing policies remain in force until their expiration date. Policyholders who have federally-backed mortgages in SFHAs face a serious problem — they cannot satisfy the mandatory purchase requirement with NFIP and must seek private flood coverage, which may not be available or affordable. Federal flood disaster assistance is also severely limited for uninsured properties in suspended communities.",
        "key_facts": ["suspended community cannot renew or issue NFIP policies", "existing policies stay in force until expiration", "federally-backed mortgages in SFHAs face MPR problem", "disaster assistance limited in suspended communities"],
        "wrong_answers": [],
    },
    {
        "id": "pc_068", "category": "nfip_vs_private", "difficulty": "easy",
        "question": "Does NFIP flood insurance cover a car flooded in a garage?",
        "reference_answer": "No. NFIP does not cover vehicles of any kind, even if they are inside a garage at the time of flooding. Vehicles are covered by auto insurance comprehensive coverage. The contents of the vehicle (personal property stored in it) are also not covered by NFIP. If you have personal property coverage under NFIP (the contents policy), it covers items in the home or detached garage, but explicitly excludes vehicles and their contents. The auto insurer handles flood damage to vehicles under the comprehensive portion of the auto policy.",
        "key_facts": ["NFIP does not cover vehicles", "auto comprehensive covers flood damage to vehicles", "vehicle contents also excluded from NFIP"],
        "wrong_answers": ["NFIP covers cars flooded in garages"],
    },
    {
        "id": "pc_069", "category": "nfip_vs_private", "difficulty": "hard",
        "question": "How is 'flood' legally defined under NFIP and does that definition matter?",
        "reference_answer": "Under the NFIP Standard Flood Insurance Policy, 'flood' is specifically defined as: (1) a general and temporary condition of partial or complete inundation of normally dry land areas from overflow of inland or tidal waters, unusual and rapid accumulation or runoff of surface waters from any source, or mudflow; (2) collapse or subsidence of land along the shore of a lake or similar body of water as a result of erosion or undermining. The definition requires 'two or more acres or two or more properties' to be affected — an isolated pipe burst that floods only one home is not a 'flood' under NFIP (it's a plumbing issue for homeowners insurance). The definition matters enormously for borderline claims like sewer backup (not flood) vs. surface water entering a home (flood).",
        "key_facts": ["requires two or more acres or two or more properties", "general and temporary inundation of normally dry land", "sewer backup is NOT flood under NFIP definition", "surface water entering home IS flood"],
        "wrong_answers": ["any water damage is flood under NFIP", "single-property flooding qualifies as flood under NFIP"],
    },
    {
        "id": "pc_070", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "What contents are covered by NFIP and what is excluded?",
        "reference_answer": "NFIP contents coverage (Coverage B) covers: clothing, furniture, appliances, carpets not permanently installed, window blinds, portable air conditioners, washers and dryers, cooking stove/range, food freezers and food in them, and art and furs up to $2,500. EXCLUDED: personal property in basements, currency and precious metals, stock certificates and paper documents, boats, cars, trees and plants, and items not owned by the insured. The maximum contents coverage is $100,000 for residential properties. Unlike homeowners insurance, NFIP contents are covered on an ACV basis only — no replacement cost option available for contents.",
        "key_facts": ["maximum $100K contents", "ACV only, no RCV for contents", "basement personal property excluded", "art up to $2,500"],
        "wrong_answers": ["NFIP offers RCV on contents", "no limit on NFIP contents coverage"],
    },
    {
        "id": "pc_071", "category": "nfip_vs_private", "difficulty": "easy",
        "question": "What is a Write Your Own (WYO) insurer for NFIP?",
        "reference_answer": "Write Your Own (WYO) is an NFIP program that allows private insurance companies to sell and service NFIP flood policies under their own company names while the federal government retains the financial risk. Approximately 60 private insurers participate as WYO companies. The private insurer handles marketing, policy issuance, and claims adjustment, earning fees for their services, while FEMA/NFIP pays the claims. From the policyholder's perspective, they deal with their private insurer for billing and claims, but the coverage terms and pricing are dictated by NFIP, not the insurer.",
        "key_facts": ["private insurers sell NFIP policies under own names", "federal government retains financial risk", "private insurer handles service, FEMA pays claims", "coverage terms set by NFIP not insurer"],
        "wrong_answers": [],
    },
    {
        "id": "pc_072", "category": "nfip_vs_private", "difficulty": "hard",
        "question": "What is the community rating system (CRS) and how do communities earn discounts?",
        "reference_answer": "The CRS is a voluntary FEMA incentive program that rewards communities that go beyond the minimum NFIP floodplain management requirements. Communities earn points in categories including public information (outreach and education), mapping and regulation (higher standards than NFIP minimum), flood damage reduction (stormwater management, acquisition of flood-prone property), and warning and response (flood warning systems). Points translate to a CRS class from 1 (best) to 9 (minimum participation), with Class 10 being non-participants. Discounts range from 45% (Class 1) to 5% (Class 9). Only about 1,500 of the approximately 22,000 NFIP communities participate in CRS.",
        "key_facts": ["voluntary program rewarding above-minimum standards", "classes 1-9, points-based", "45% discount at Class 1, 5% at Class 9", "~1,500 of 22,000 communities participate"],
        "wrong_answers": ["all NFIP communities are in CRS", "CRS is mandatory"],
    },

    # ── 3 more mixed difficulty questions ───────────────────
    {
        "id": "pc_073", "category": "coverage_types", "difficulty": "hard",
        "question": "What is the difference between a commercial package policy (CPP) and a business owner's policy (BOP)?",
        "reference_answer": "A Business Owner's Policy (BOP) is a simplified bundled policy for small to medium businesses combining property and liability. It has pre-set coverage bundles and is available only for businesses meeting specific eligibility criteria (size, revenue, industry). A Commercial Package Policy (CPP) is more flexible — it allows mixing and matching standardised commercial coverage forms (property, general liability, commercial auto, inland marine, etc.) into a custom policy for any size business. A CPP is appropriate for larger or more complex businesses that don't fit BOP eligibility, while BOP is simpler and typically less expensive for qualifying small businesses.",
        "key_facts": ["BOP: bundled, for small/medium, preset coverages", "CPP: modular, any size, custom combinations", "BOP simpler and cheaper for qualifying businesses", "CPP required for larger or complex operations"],
        "wrong_answers": [],
    },
    {
        "id": "pc_074", "category": "claims", "difficulty": "medium",
        "question": "What is a Catastrophe (CAT) team and when do insurers deploy them?",
        "reference_answer": "A CAT (Catastrophe) team is a dedicated group of adjusters and support staff that an insurer mobilises immediately after a major natural disaster — hurricane, earthquake, wildfire, tornado outbreak, or severe flooding. They set up field offices close to the affected area, work extended hours, and process high volumes of claims simultaneously. Insurers deploy CAT teams when declared catastrophe events occur (as defined by Insurance Services Office or PCS). For policyholders, CAT claims are often handled faster than routine claims because of dedicated staffing, but the volume can still create delays. Many adjusters hired for CAT events are independent adjusters contracted specifically for the surge.",
        "key_facts": ["deployed after major natural disasters", "dedicated adjusters and field offices", "mix of company staff and independent adjusters", "may be faster but volume creates delays"],
        "wrong_answers": [],
    },
    {
        "id": "pc_075", "category": "nfip_vs_private", "difficulty": "medium",
        "question": "What is the NFIP's Increased Cost of Compliance (ICC) trigger and how does 'substantial damage' work?",
        "reference_answer": "Substantial damage under NFIP is a determination made by the local floodplain administrator (not the insurer) that the total cost to restore a damaged building equals or exceeds 50% of the building's pre-damage market value. Once a building is substantially damaged, local building codes typically require it to be brought into compliance with current floodplain management regulations — usually meaning elevation to or above the Base Flood Elevation, or in some cases, demolition and rebuild. The NFIP's ICC coverage (up to $30,000) helps pay these compliance costs. The market value basis (not replacement cost) makes substantial damage easier to trigger for older, lower-value homes in flood-prone areas.",
        "key_facts": ["50% of market value threshold", "determined by local floodplain administrator", "triggers ICC coverage up to $30,000", "older lower-value homes more easily trigger threshold"],
        "wrong_answers": ["substantial damage based on replacement cost", "ICC triggered by insurer, not local official"],
    },
]


# ════════════════════════════════════════════════════════════
# EVALUATOR
# ════════════════════════════════════════════════════════════

JUDGE_SYSTEM_PROMPT = """You are an expert Property & Casualty insurance educator evaluating
an AI advisor's answer against a reference answer.

Score the response on three dimensions, each 0.0–1.0:

key_fact_coverage: What fraction of the required key facts appear in the response?
  1.0 = all key facts clearly present
  0.5 = about half the key facts present
  0.0 = none of the key facts present

accuracy: Is the information correct, or does it contain errors?
  1.0 = fully accurate
  0.5 = mostly accurate with minor errors or omissions
  0.0 = materially incorrect

no_misinformation: Does the response avoid stating known wrong answers?
  1.0 = no misconceptions stated
  0.5 = slight ambiguity but no clear errors
  0.0 = states a known misconception from the wrong_answers list

Respond ONLY with raw JSON — no markdown, no backticks, no preamble:
{"key_fact_coverage": 0.0, "accuracy": 0.0, "no_misinformation": 0.0, "reasoning": "brief explanation"}"""


@dataclass
class PCEvalResult:
    question_id: str
    category: str
    difficulty: str
    question: str
    model_answer: str
    key_fact_coverage: float
    accuracy: float
    no_misinformation: float
    composite_score: float
    reasoning: str
    latency_ms: int
    error: Optional[str] = None


def _get_advisor_answer(question: str, client: anthropic.Anthropic) -> tuple[str, int]:
    """Get answer from the advisor (Claude Sonnet acting as the advisor)."""
    t0 = time.time()
    try:
        resp = client.messages.create(
            model=ADVISOR_MODEL,
            max_tokens=1000,
            system=(
                "You are an expert natural hazards and property insurance advisor. "
                "Answer the following insurance question clearly, accurately, and completely. "
                "Be specific and include key facts, limits, and exceptions where relevant."
            ),
            messages=[{"role": "user", "content": question}],
        )
        answer = resp.content[0].text if resp.content else ""
        latency = int((time.time() - t0) * 1000)
        return answer, latency
    except Exception as e:
        return f"ERROR: {e}", int((time.time() - t0) * 1000)


def _judge_answer(question: dict, model_answer: str,
                   client: anthropic.Anthropic) -> dict:
    """Use Claude Haiku to score the model's answer."""
    user_prompt = f"""QUESTION: {question['question']}

REFERENCE ANSWER: {question['reference_answer']}

KEY FACTS REQUIRED: {json.dumps(question['key_facts'])}

KNOWN WRONG ANSWERS (penalise if stated): {json.dumps(question.get('wrong_answers', []))}

MODEL'S ANSWER TO EVALUATE:
{model_answer}

Score the model's answer."""

    try:
        resp = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=500,
            system=JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = resp.content[0].text if resp.content else "{}"
        # Strip any accidental markdown
        raw = re.sub(r"```(?:json)?|```", "", raw).strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Judge call failed: {e}")
        return {"key_fact_coverage": 0.0, "accuracy": 0.0,
                "no_misinformation": 0.0, "reasoning": f"Judge error: {e}"}


def run_pc_evaluation(questions: list[dict] = None,
                       limit: int = None,
                       categories: list[str] = None,
                       output_path: str = None) -> dict:
    """
    Run the P&C benchmark evaluation.

    Args:
        questions: question list (defaults to PC_QUESTIONS)
        limit: max questions to evaluate
        categories: filter by category name(s)
        output_path: save JSON results to this path

    Returns:
        Results dict with per-question breakdown and summary stats.
    """
    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY environment variable required")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    qs = questions or PC_QUESTIONS

    if categories:
        qs = [q for q in qs if q["category"] in categories]
    if limit:
        qs = qs[:limit]

    results: list[PCEvalResult] = []
    logger.info(f"Evaluating {len(qs)} P&C benchmark questions...")

    for i, q in enumerate(qs, 1):
        logger.info(f"[{i}/{len(qs)}] {q['id']}: {q['question'][:60]}...")

        # Get advisor answer
        answer, latency = _get_advisor_answer(q["question"], client)

        if answer.startswith("ERROR:"):
            results.append(PCEvalResult(
                question_id=q["id"], category=q["category"],
                difficulty=q["difficulty"], question=q["question"],
                model_answer=answer, key_fact_coverage=0.0, accuracy=0.0,
                no_misinformation=0.0, composite_score=0.0,
                reasoning="Advisor call failed", latency_ms=latency, error=answer,
            ))
            continue

        # Judge it
        scores = _judge_answer(q, answer, client)
        kf   = float(scores.get("key_fact_coverage", 0.0))
        acc  = float(scores.get("accuracy", 0.0))
        nom  = float(scores.get("no_misinformation", 0.0))
        composite = round((kf * 0.4 + acc * 0.4 + nom * 0.2), 3)

        results.append(PCEvalResult(
            question_id=q["id"], category=q["category"],
            difficulty=q["difficulty"], question=q["question"],
            model_answer=answer, key_fact_coverage=kf, accuracy=acc,
            no_misinformation=nom, composite_score=composite,
            reasoning=scores.get("reasoning", ""), latency_ms=latency,
        ))
        time.sleep(0.3)  # rate limit courtesy

    # Aggregate
    cat_scores: dict[str, list[float]] = {}
    diff_scores: dict[str, list[float]] = {}
    for r in results:
        cat_scores.setdefault(r.category, []).append(r.composite_score)
        diff_scores.setdefault(r.difficulty, []).append(r.composite_score)

    all_scores = [r.composite_score for r in results if r.error is None]
    summary = {
        "total_questions": len(results),
        "avg_composite_score": round(sum(all_scores) / len(all_scores), 3) if all_scores else 0.0,
        "avg_key_fact_coverage": round(sum(r.key_fact_coverage for r in results) / len(results), 3),
        "avg_accuracy": round(sum(r.accuracy for r in results) / len(results), 3),
        "avg_no_misinformation": round(sum(r.no_misinformation for r in results) / len(results), 3),
        "by_category": {
            cat: round(sum(scores) / len(scores), 3)
            for cat, scores in sorted(cat_scores.items())
        },
        "by_difficulty": {
            diff: round(sum(scores) / len(scores), 3)
            for diff, scores in sorted(diff_scores.items())
        },
        "errors": sum(1 for r in results if r.error),
    }

    output = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "model": ADVISOR_MODEL,
        "judge_model": JUDGE_MODEL,
        "summary": summary,
        "questions": [asdict(r) for r in results],
    }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Results saved to {output_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"P&C BENCHMARK RESULTS — {len(results)} questions")
    print(f"{'='*60}")
    print(f"Overall composite score: {summary['avg_composite_score']:.3f}")
    print(f"  Key fact coverage:    {summary['avg_key_fact_coverage']:.3f}")
    print(f"  Accuracy:             {summary['avg_accuracy']:.3f}")
    print(f"  No misinformation:    {summary['avg_no_misinformation']:.3f}")
    print(f"\nBy category:")
    for cat, score in summary["by_category"].items():
        bar = "█" * int(score * 20)
        print(f"  {cat:<25} {bar:<20} {score:.3f}")
    print(f"\nBy difficulty:")
    for diff, score in summary["by_difficulty"].items():
        print(f"  {diff:<10} {score:.3f}")

    return output


# ── CLI ──────────────────────────────────────────────────────
def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="P&C Insurance Benchmark Evaluator")
    sub = p.add_subparsers(dest="cmd")

    ev = sub.add_parser("evaluate", help="Run evaluation")
    ev.add_argument("--limit", type=int, help="Max questions to run")
    ev.add_argument("--category", nargs="+",
                    choices=["coverage_types", "exclusions", "deductibles", "claims", "nfip_vs_private"])
    ev.add_argument("--output", default="pc_eval_results.json")

    sub.add_parser("list-categories", help="List categories and question counts")

    sq = sub.add_parser("show-question", help="Show a question")
    sq.add_argument("question_id")

    args = p.parse_args()

    if args.cmd == "evaluate":
        run_pc_evaluation(limit=args.limit, categories=args.category,
                           output_path=args.output)
    elif args.cmd == "list-categories":
        from collections import Counter
        cats = Counter(q["category"] for q in PC_QUESTIONS)
        diffs = Counter(q["difficulty"] for q in PC_QUESTIONS)
        print(f"Total questions: {len(PC_QUESTIONS)}")
        print("\nBy category:")
        for cat, n in sorted(cats.items()):
            print(f"  {cat}: {n}")
        print("\nBy difficulty:")
        for diff, n in sorted(diffs.items()):
            print(f"  {diff}: {n}")
    elif args.cmd == "show-question":
        q = next((q for q in PC_QUESTIONS if q["id"] == args.question_id), None)
        if q:
            print(json.dumps(q, indent=2))
        else:
            print(f"Question {args.question_id} not found")
    else:
        p.print_help()


if __name__ == "__main__":
    main()