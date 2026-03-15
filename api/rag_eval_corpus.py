"""
RAG Evaluation Corpus
Natural Hazards Insurance Advisor

Ground truth question → answer pairs for evaluating RAG retrieval quality.
Each entry defines:
  - question: the user query to test
  - expected_keywords: words that MUST appear in retrieved chunks
  - expected_doc: short_name of the document that should be retrieved
  - expected_section: section title that should be in top-3 results
  - category: topic area for grouped reporting
  - difficulty: easy / medium / hard

Run evaluation:
  python3 api/rag_eval.py

Scoring:
  - Recall@3: was the right chunk in the top 3 results?
  - Recall@5: was the right chunk in the top 5 results?
  - MRR: mean reciprocal rank of the correct chunk
  - Keyword hit: did ANY top-3 chunk contain the expected keywords?
"""

EVAL_QUESTIONS = [

    # ================================================================
    # FLOOD / NFIP
    # ================================================================
    {
        "id": "flood_001",
        "question": "Does NFIP flood insurance cover my finished basement?",
        "expected_keywords": ["basement", "contents", "not covered"],
        "expected_doc": "nfip_sfip_dwelling",
        "expected_section": "Basement Coverage — Special Rules",
        "category": "flood_nfip",
        "difficulty": "easy",
    },
    {
        "id": "flood_002",
        "question": "What is the maximum building coverage under NFIP?",
        "expected_keywords": ["250,000", "maximum", "building"],
        "expected_doc": "nfip_summary_of_coverage",
        "expected_section": None,
        "category": "flood_nfip",
        "difficulty": "easy",
    },
    {
        "id": "flood_003",
        "question": "How long is the waiting period for NFIP flood insurance?",
        "expected_keywords": ["30-day", "waiting period"],
        "expected_doc": "nfip_sfip_dwelling",
        "expected_section": None,
        "category": "flood_nfip",
        "difficulty": "easy",
    },
    {
        "id": "flood_004",
        "question": "Does flood insurance cover additional living expenses when I am displaced?",
        "expected_keywords": ["loss of use", "additional living", "not covered", "ALE"],
        "expected_doc": "nfip_sfip_dwelling",
        "expected_section": None,
        "category": "flood_nfip",
        "difficulty": "medium",
    },
    {
        "id": "flood_005",
        "question": "What is Risk Rating 2.0 and how does it affect my flood insurance premium?",
        "expected_keywords": ["Risk Rating 2.0", "FEMA", "2021", "property"],
        "expected_doc": "nfip_summary_of_coverage",
        "expected_section": "NFIP vs Private Flood Insurance",
        "category": "flood_nfip",
        "difficulty": "medium",
    },
    {
        "id": "flood_006",
        "question": "What deductible options are available under NFIP?",
        "expected_keywords": ["deductible", "1,000", "10,000"],
        "expected_doc": "nfip_sfip_dwelling",
        "expected_section": "Article VI — Deductibles and Claims",
        "category": "flood_nfip",
        "difficulty": "easy",
    },
    {
        "id": "flood_007",
        "question": "Are contents in my basement covered by NFIP flood insurance?",
        "expected_keywords": ["basement", "contents", "not covered"],
        "expected_doc": "nfip_sfip_dwelling",
        "expected_section": "Basement Coverage — Special Rules",
        "category": "flood_nfip",
        "difficulty": "easy",
    },
    {
        "id": "flood_008",
        "question": "What is an elevation certificate and does it reduce my flood insurance premium?",
        "expected_keywords": ["elevation certificate", "BFE", "premium", "reduce"],
        "expected_doc": "nfip_summary_of_coverage",
        "expected_section": "Flood Zones and Risk Levels",
        "category": "flood_nfip",
        "difficulty": "medium",
    },
    {
        "id": "flood_009",
        "question": "How do I file a flood insurance claim under NFIP?",
        "expected_keywords": ["60 days", "proof of loss", "claim", "report"],
        "expected_doc": "nfip_sfip_dwelling",
        "expected_section": "Article VI — Deductibles and Claims",
        "category": "flood_nfip",
        "difficulty": "medium",
    },
    {
        "id": "flood_010",
        "question": "What flood zones are considered Special Flood Hazard Areas?",
        "expected_keywords": ["Zone A", "Zone AE", "Zone V", "SFHA", "1%"],
        "expected_doc": "nfip_summary_of_coverage",
        "expected_section": "Flood Zones and Risk Levels",
        "category": "flood_nfip",
        "difficulty": "easy",
    },

    # ================================================================
    # PRIVATE FLOOD VS NFIP
    # ================================================================
    {
        "id": "pvt_flood_001",
        "question": "What are the advantages of private flood insurance over NFIP?",
        "expected_keywords": ["ALE", "additional living", "higher limits", "replacement cost"],
        "expected_doc": "private_flood_vs_nfip",
        "expected_section": "Private Flood Insurance — When It Beats NFIP",
        "category": "private_flood",
        "difficulty": "medium",
    },
    {
        "id": "pvt_flood_002",
        "question": "Does private flood insurance cover additional living expenses?",
        "expected_keywords": ["ALE", "additional living expenses", "private", "NFIP does not"],
        "expected_doc": "private_flood_vs_nfip",
        "expected_section": "Private Flood Insurance — When It Beats NFIP",
        "category": "private_flood",
        "difficulty": "easy",
    },
    {
        "id": "pvt_flood_003",
        "question": "Can I use private flood insurance instead of NFIP for my federally backed mortgage?",
        "expected_keywords": ["mortgage", "Fannie Mae", "Freddie Mac", "lender", "accepted"],
        "expected_doc": "private_flood_vs_nfip",
        "expected_section": "How to Decide Between NFIP and Private Flood",
        "category": "private_flood",
        "difficulty": "hard",
    },
    {
        "id": "pvt_flood_004",
        "question": "Which private flood insurance companies are available?",
        "expected_keywords": ["Neptune", "Palomar", "Selective", "Wright"],
        "expected_doc": "private_flood_vs_nfip",
        "expected_section": "Private Flood Insurance — Key Providers and Market",
        "category": "private_flood",
        "difficulty": "medium",
    },
    {
        "id": "pvt_flood_005",
        "question": "What is excess flood insurance and how does it work with NFIP?",
        "expected_keywords": ["excess", "250,000", "layer", "above NFIP"],
        "expected_doc": "private_flood_vs_nfip",
        "expected_section": "Private Flood Insurance — Key Providers and Market",
        "category": "private_flood",
        "difficulty": "hard",
    },

    # ================================================================
    # EARTHQUAKE INSURANCE
    # ================================================================
    {
        "id": "quake_001",
        "question": "Does my homeowner insurance cover earthquake damage?",
        "expected_keywords": ["excluded", "earth movement", "separate", "earthquake insurance"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "Why Standard Homeowner Insurance Does Not Cover Earthquakes",
        "category": "earthquake",
        "difficulty": "easy",
    },
    {
        "id": "quake_002",
        "question": "What is the California Earthquake Authority CEA?",
        "expected_keywords": ["CEA", "California Earthquake Authority", "publicly managed"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "California Earthquake Authority (CEA)",
        "category": "earthquake",
        "difficulty": "easy",
    },
    {
        "id": "quake_003",
        "question": "How does the earthquake insurance deductible work in California?",
        "expected_keywords": ["percentage", "deductible", "10%", "15%", "dwelling coverage"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "California Earthquake Authority (CEA)",
        "category": "earthquake",
        "difficulty": "medium",
    },
    {
        "id": "quake_004",
        "question": "What is seismic retrofitting and does it reduce earthquake insurance premiums?",
        "expected_keywords": ["retrofit", "cripple wall", "bolting", "discount", "premium"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "Seismic Retrofitting and Premium Discounts",
        "category": "earthquake",
        "difficulty": "medium",
    },
    {
        "id": "quake_005",
        "question": "Is earthquake insurance necessary in Oklahoma?",
        "expected_keywords": ["Oklahoma", "induced seismicity", "wastewater", "injection"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "Earthquake Insurance Outside California",
        "category": "earthquake",
        "difficulty": "hard",
    },
    {
        "id": "quake_006",
        "question": "Does earthquake insurance cover tsunami damage?",
        "expected_keywords": ["tsunami", "flood", "separate", "not covered", "earthquake"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "What is Not Covered by Earthquake Insurance",
        "category": "earthquake",
        "difficulty": "hard",
    },
    {
        "id": "quake_007",
        "question": "What is the Cascadia Subduction Zone risk for Pacific Northwest homeowners?",
        "expected_keywords": ["Cascadia", "magnitude 9", "Pacific Northwest", "Washington", "Oregon"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "Earthquake Insurance Outside California",
        "category": "earthquake",
        "difficulty": "hard",
    },

    # ================================================================
    # WILDFIRE INSURANCE
    # ================================================================
    {
        "id": "fire_001",
        "question": "Does my homeowner insurance cover wildfire damage?",
        "expected_keywords": ["wildfire", "covered", "standard", "homeowner", "fire"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "Wildfire Coverage Under Standard Homeowner Policies",
        "category": "wildfire",
        "difficulty": "easy",
    },
    {
        "id": "fire_002",
        "question": "What is the California FAIR Plan?",
        "expected_keywords": ["FAIR Plan", "last resort", "California", "fire insurance"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "California FAIR Plan",
        "category": "wildfire",
        "difficulty": "easy",
    },
    {
        "id": "fire_003",
        "question": "What does the California FAIR Plan not cover?",
        "expected_keywords": ["liability", "theft", "ALE", "loss of use", "not covered"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "California FAIR Plan",
        "category": "wildfire",
        "difficulty": "medium",
    },
    {
        "id": "fire_004",
        "question": "What is defensible space and how does it affect my insurance?",
        "expected_keywords": ["defensible space", "30 feet", "100 feet", "vegetation", "insurance"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "Defensible Space",
        "category": "wildfire",
        "difficulty": "medium",
    },
    {
        "id": "fire_005",
        "question": "Why are insurers non-renewing policies in California wildfire areas?",
        "expected_keywords": ["non-renewal", "State Farm", "Allstate", "California", "pulled back"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "The Insurance Non-Renewal Crisis",
        "category": "wildfire",
        "difficulty": "medium",
    },
    {
        "id": "fire_006",
        "question": "What is a Difference in Conditions policy and when do I need one?",
        "expected_keywords": ["Difference in Conditions", "DIC", "FAIR Plan", "gaps"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "California FAIR Plan",
        "category": "wildfire",
        "difficulty": "hard",
    },
    {
        "id": "fire_007",
        "question": "Does wildfire smoke damage count as a covered loss?",
        "expected_keywords": ["smoke damage", "covered", "wildfire", "flames"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "Wildfire Coverage Under Standard Homeowner Policies",
        "category": "wildfire",
        "difficulty": "medium",
    },
    {
        "id": "fire_008",
        "question": "What is guaranteed replacement cost coverage for wildfire?",
        "expected_keywords": ["guaranteed replacement cost", "GRC", "rebuild", "cost"],
        "expected_doc": "wildfire_home_insurance",
        "expected_section": "Wildfire Coverage Under Standard Homeowner Policies",
        "category": "wildfire",
        "difficulty": "hard",
    },

    # ================================================================
    # WIND AND HURRICANE INSURANCE
    # ================================================================
    {
        "id": "wind_001",
        "question": "What is a named storm deductible?",
        "expected_keywords": ["named storm", "deductible", "percentage", "hurricane"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Named Storm and Hurricane Deductibles",
        "category": "wind_hurricane",
        "difficulty": "easy",
    },
    {
        "id": "wind_002",
        "question": "Does homeowner insurance cover hurricane storm surge flooding?",
        "expected_keywords": ["storm surge", "flood", "not covered", "separate flood policy"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Wind Coverage in Standard Homeowner Policies",
        "category": "wind_hurricane",
        "difficulty": "medium",
    },
    {
        "id": "wind_003",
        "question": "What is Citizens Property Insurance in Florida?",
        "expected_keywords": ["Citizens", "Florida", "insurer of last resort", "residual"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Wind Insurance in Coastal States",
        "category": "wind_hurricane",
        "difficulty": "easy",
    },
    {
        "id": "wind_004",
        "question": "How much additional living expenses coverage do I need after a hurricane?",
        "expected_keywords": ["ALE", "additional living expenses", "24 months", "duration", "limit"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Additional Living Expenses (ALE) After a Hurricane",
        "category": "wind_hurricane",
        "difficulty": "medium",
    },
    {
        "id": "wind_005",
        "question": "What is assignment of benefits AOB and why is it dangerous?",
        "expected_keywords": ["assignment of benefits", "AOB", "contractor", "fraud", "rights"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Hurricane Preparedness and Claims Documentation",
        "category": "wind_hurricane",
        "difficulty": "hard",
    },
    {
        "id": "wind_006",
        "question": "What is the Texas Windstorm Insurance Association TWIA?",
        "expected_keywords": ["TWIA", "Texas", "wind", "hail", "coastal"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Wind Insurance in Coastal States",
        "category": "wind_hurricane",
        "difficulty": "medium",
    },
    {
        "id": "wind_007",
        "question": "How does a hurricane deductible differ from a named storm deductible?",
        "expected_keywords": ["hurricane deductible", "named storm", "Category 1", "tropical storm"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Named Storm and Hurricane Deductibles",
        "category": "wind_hurricane",
        "difficulty": "hard",
    },

    # ================================================================
    # CAT BONDS AND INSURANCE MARKETS
    # ================================================================
    {
        "id": "cat_001",
        "question": "What is a catastrophe bond and how does it work?",
        "expected_keywords": ["catastrophe bond", "cat bond", "investor", "principal", "trigger"],
        "expected_doc": "catastrophe_bonds_insurance_markets",
        "expected_section": "What Are Catastrophe Bonds and Why Do They Exist",
        "category": "cat_bonds",
        "difficulty": "easy",
    },
    {
        "id": "cat_002",
        "question": "Why did flood insurance premiums spike after Hurricane Ian?",
        "expected_keywords": ["Hurricane Ian", "reinsurance", "capacity", "premiums", "hard market"],
        "expected_doc": "catastrophe_bonds_insurance_markets",
        "expected_section": "The Insurance Market Cycle",
        "category": "cat_bonds",
        "difficulty": "medium",
    },
    {
        "id": "cat_003",
        "question": "What is basis risk in a catastrophe bond?",
        "expected_keywords": ["basis risk", "trigger", "mismatch", "index", "industry loss"],
        "expected_doc": "catastrophe_bonds_insurance_markets",
        "expected_section": "Cat Bond Triggers",
        "category": "cat_bonds",
        "difficulty": "hard",
    },
    {
        "id": "cat_004",
        "question": "What caused the Florida insurance insolvency crisis in 2022?",
        "expected_keywords": ["Florida", "insolvency", "reinsurance", "Hurricane Ian", "Citizens"],
        "expected_doc": "catastrophe_bonds_insurance_markets",
        "expected_section": "How Reinsurance Affects Your Insurance Coverage",
        "category": "cat_bonds",
        "difficulty": "hard",
    },
    {
        "id": "cat_005",
        "question": "How do I check if my insurance company is financially strong?",
        "expected_keywords": ["AM Best", "A-", "financial strength", "rating", "guaranty fund"],
        "expected_doc": "catastrophe_bonds_insurance_markets",
        "expected_section": "How Reinsurance Affects Your Insurance Coverage",
        "category": "cat_bonds",
        "difficulty": "medium",
    },

    # ================================================================
    # CROSS-HAZARD / GENERAL
    # ================================================================
    {
        "id": "cross_001",
        "question": "What insurance do I need if I live in a hurricane prone area?",
        "expected_keywords": ["flood insurance", "wind", "storm surge", "NFIP", "hurricane"],
        "expected_doc": "wind_hurricane_insurance",
        "expected_section": "Wind Coverage in Standard Homeowner Policies",
        "category": "cross_hazard",
        "difficulty": "medium",
    },
    {
        "id": "cross_002",
        "question": "What natural disaster insurance is NOT covered by a standard homeowner policy?",
        "expected_keywords": ["flood", "earthquake", "excluded", "separate policy"],
        "expected_doc": "homeowner_flood_gap",
        "expected_section": None,
        "category": "cross_hazard",
        "difficulty": "easy",
    },
    {
        "id": "cross_003",
        "question": "What is the difference between actual cash value and replacement cost value?",
        "expected_keywords": ["actual cash value", "ACV", "replacement cost", "depreciation"],
        "expected_doc": "homeowner_flood_gap",
        "expected_section": "Insurance Glossary — Key Terms",
        "category": "cross_hazard",
        "difficulty": "easy",
    },
    {
        "id": "cross_004",
        "question": "Should I get earthquake insurance if I live near the New Madrid Seismic Zone?",
        "expected_keywords": ["New Madrid", "Missouri", "Tennessee", "earthquake", "available"],
        "expected_doc": "earthquake_insurance_guide",
        "expected_section": "Earthquake Insurance Outside California",
        "category": "cross_hazard",
        "difficulty": "hard",
    },
    {
        "id": "cross_005",
        "question": "What is the hard insurance market and why does it matter to homeowners?",
        "expected_keywords": ["hard market", "premiums", "capacity", "reinsurance", "tighten"],
        "expected_doc": "catastrophe_bonds_insurance_markets",
        "expected_section": "The Insurance Market Cycle",
        "category": "cross_hazard",
        "difficulty": "medium",
    },
]


# Category summary
CATEGORIES = {
    "flood_nfip": "NFIP Flood Insurance",
    "private_flood": "Private Flood Insurance",
    "earthquake": "Earthquake Insurance",
    "wildfire": "Wildfire Insurance",
    "wind_hurricane": "Wind and Hurricane Insurance",
    "cat_bonds": "Catastrophe Bonds and Markets",
    "cross_hazard": "Cross-Hazard and General",
}

if __name__ == "__main__":
    from collections import Counter
    cats = Counter(q["category"] for q in EVAL_QUESTIONS)
    diffs = Counter(q["difficulty"] for q in EVAL_QUESTIONS)
    print(f"Total eval questions: {len(EVAL_QUESTIONS)}")
    print("\nBy category:")
    for cat, count in cats.most_common():
        print(f"  {CATEGORIES.get(cat, cat)}: {count}")
    print("\nBy difficulty:")
    for diff, count in diffs.most_common():
        print(f"  {diff}: {count}")