"""
RAG Document Corpus — Phase 6
Natural Hazards Insurance Advisor

Contains curated insurance policy knowledge for the RAG system.
Sources:
  - NFIP Standard Flood Insurance Policy (public domain, FEMA)
  - NFIP Summary of Coverage (public domain, FEMA)
  - General insurance guidance (educational)

Each document is a dict with:
  short_name, display_name, doc_type, source_url, effective_date, sections
Each section is a dict with:
  title, text (will be chunked automatically)
"""

DOCUMENTS = [

    # ============================================================
    # DOCUMENT 1: NFIP STANDARD FLOOD INSURANCE POLICY
    # Source: FEMA F-122, public domain
    # ============================================================
    {
        "short_name": "nfip_sfip_dwelling",
        "display_name": "NFIP Standard Flood Insurance Policy — Dwelling Form",
        "doc_type": "nfip_policy",
        "source_url": "https://www.fema.gov/flood-insurance/work-with-nfip/policy-forms",
        "effective_date": "2021-10-01",
        "version": "Oct 2021",
        "sections": [
            {
                "title": "Agreement and Definitions",
                "text": """
The NFIP Standard Flood Insurance Policy (SFIP) Dwelling Form is issued by the Federal Emergency Management Agency (FEMA) under the National Flood Insurance Program (NFIP). By accepting this policy, you agree to the terms and conditions set forth. FEMA is the insurer on this policy.

DEFINITIONS:
- Flood: A general and temporary condition of partial or complete inundation of two or more acres of normally dry land area or of two or more properties from: overflow of inland or tidal waters; unusual and rapid accumulation or runoff of surface waters from any source; mudflow; or collapse or subsidence of land along the shore of a lake or similar body of water as a result of erosion or undermining caused by waves or currents of water exceeding anticipated cyclical levels that result in a flood.
- Building: A structure with two or more outside rigid walls and a fully secured roof that is affixed to a permanent site. A building does not include a gas or liquid storage tank, a recreational vehicle or trailer, or a travel trailer.
- Elevated building: A non-basement building that has its lowest elevated floor raised above ground level by foundation walls, shear walls, posts, piers, pilings, or columns.
- Post-FIRM building: A building for which construction or substantial improvement occurred after December 31, 1974, or on or after the effective date of an initial FIRM, whichever is later.
- Replacement cost value: The cost to replace an insured building with the same kind of material and construction without deduction for depreciation.
- Actual cash value: The replacement cost value at the time of loss minus the value of its physical depreciation.
"""
            },
            {
                "title": "Article I — Coverage A: Building Property",
                "text": """
We insure against direct physical loss by or from flood to the building described on the Declarations Page.

WHAT WE COVER:
We cover the building described on the Declarations Page. This policy covers the following:
1. The insured building and its foundation.
2. The electrical and plumbing systems.
3. Central air conditioning equipment, furnaces, and water heaters.
4. Refrigerators, cooking stoves, and built-in appliances such as dishwashers.
5. Permanently installed carpeting over unfinished flooring.
6. Permanently installed paneling, wallboard, bookcases, and cabinets.
7. Window blinds.
8. Detached garages (up to 10 percent of Building Property coverage).
9. Fuel tanks, well water tanks and pumps, and solar energy equipment.

BUILDING COVERAGE LIMITS:
Maximum coverage for single-family residential buildings: $250,000.
Coverage is provided on a replacement cost basis for post-FIRM single-family primary residences when insured for 80% or more of the building's replacement cost value, or to the maximum available under the NFIP.

WHAT WE DO NOT COVER:
1. Personal property of any kind.
2. Outdoor swimming pools, hot tubs, and spas.
3. Fences, seawalls, and retaining walls.
4. Piers, docks, and wharves.
5. Land, including lawn, trees, shrubs, plants, growing crops, or animals.
6. Underground structures and equipment including wells, septic tanks, and septic systems.
7. Decks and patios.
8. Walks, walkways, decks, driveways, patios and other surfaces.
9. Currency, precious metals, and valuable papers.
10. Most self-propelled vehicles and their equipment.
"""
            },
            {
                "title": "Article II — Coverage B: Personal Property",
                "text": """
We insure against direct physical loss by or from flood to personal property inside the insured building.

WHAT WE COVER — PERSONAL PROPERTY:
1. Personal property you own or used by members of your household.
2. Portable and window air conditioners.
3. Portable microwave ovens and portable dishwashers.
4. Carpets not included in building coverage.
5. Clothes washers and dryers.
6. Food freezers and the food in them.
7. Curtains.
8. Original artwork and furs (up to $2,500 each).
9. Certain valuable items (up to $2,500 each).

PERSONAL PROPERTY COVERAGE LIMITS:
Maximum coverage: $100,000 for residential buildings.
Coverage is provided on an actual cash value basis.

WHAT WE DO NOT COVER — PERSONAL PROPERTY:
1. Artwork, photographs, rare books, autographed items, jewelry, watches, precious stones, statues, or other collectibles, unless otherwise noted.
2. Animals.
3. Currency, coin, precious metals.
4. Motor vehicles and their parts.
5. Property not inside an insured building.
6. Recreational vehicles.
7. Property held for sale.

SPECIAL LIMITS:
- Items in basements: Personal property in basements is very limited. NFIP coverage for items below ground level (in basements) is extremely restricted. Most personal property in basements is NOT covered.
- Items below lowest elevated floor: Personal property below the lowest elevated floor of an elevated post-FIRM building is not covered.
"""
            },
            {
                "title": "Article III — Coverage C: Other Coverages",
                "text": """
DEBRIS REMOVAL:
We will pay the expense to remove non-owned debris on or in the insured property after a flood. We will also pay the cost to move your insured property away from a flood or imminent flood. We will pay up to $1,000 per household.

LOSS AVOIDANCE MEASURES:
If you move insured personal property to avoid a flood, we cover any direct physical loss by or from flood to that property up to $1,000.

CONDOMINIUM LOSS ASSESSMENTS:
We cover loss assessments charged to you as a unit owner in a condominium association, but only if the loss is due to flood damage to the building and you are a unit owner within the building.

COVERAGE THAT IS NOT INCLUDED:
The following are NOT covered:
1. Loss of use (additional living expenses while displaced).
2. Business interruption or lost business income.
3. Any financial loss caused by the flood.
4. Loss of access to the insured property.
5. Cost of temporary housing.
6. Emotional distress or inconvenience.
"""
            },
            {
                "title": "Article IV — Property Not Covered",
                "text": """
We do not cover:
1. Personal property not inside the fully enclosed building.
2. A building and personal property in it located entirely in, on, or over water or seaward of mean high tide.
3. Open structures including a building used as a boathouse or any structure in which the use is open to the outside.
4. Recreational vehicles other than travel trailers described in the Definitions section, whether affixed to a permanent foundation or on wheels.
5. Self-propelled vehicles or machines, including their parts and equipment.
6. Land, land values, lawns, trees, shrubs, plants, growing crops, or animals.
7. Accounts, bills, coins, currency, deeds, evidences of debt, medals, money, scrip, stored value cards, postage stamps, securities, bullion, manuscripts, or other valuable papers.
8. Underground structures and equipment, including wells, septic tanks, septic systems, cisterns, and related equipment.
9. Those portions of walks, walkways, decks, driveways, patios and other surfaces, all whether protected by a roof or not, located outside the perimeter exterior walls of the insured building.
10. Containment systems for hazardous waste or other hazardous materials.
"""
            },
            {
                "title": "Article V — Exclusions",
                "text": """
We do not insure for loss caused directly or indirectly by any of the following:

EARTH MOVEMENT:
Earthquake, landslide, land subsidence, sinkholes, destabilization or movement of land that results from accumulation of water in subsurface land areas, or gradual erosion. We do cover losses from sinkholes caused by flooding.

SEWER BACKUP:
Any sewer backup or overflow, unless the backup or overflow is directly caused by flood conditions.

WATER DAMAGE:
Seepage, leakage, or ground water accumulation that is not caused by a flood. This includes moisture, mildew, or mold damage.

ADDITIONAL LIVING EXPENSES:
We do not cover any expense you incur due to any loss of use of the property, including business interruption losses, rental income losses, additional living expenses, or the costs of temporary housing. This is a major gap — if your home is uninhabitable after a flood, you must cover your own temporary housing costs.

GRADUAL DETERIORATION:
We do not cover loss due to slow deterioration, corrosion, or contamination over time.

WIND:
Wind-driven rain that enters through a window or door that has not been damaged by flooding.

NOTE: Wind damage, including hurricane wind damage, is typically covered by your homeowner's insurance policy, not flood insurance. Flood insurance covers WATER damage only. It is critical to understand this distinction when filing claims after a hurricane.
"""
            },
            {
                "title": "Article VI — Deductibles and Claims",
                "text": """
DEDUCTIBLES:
Your deductible is shown on the Declarations Page. The deductible applies separately to Building Coverage and Contents Coverage.

Standard NFIP deductibles range from $1,000 to $10,000. Higher deductibles result in lower premiums.

For properties in Special Flood Hazard Areas (SFHA) with federally backed mortgages, higher deductibles may be required.

CLAIMS PROCESS:
1. Report the loss: Contact your insurance agent or company within 60 days of the flood event.
2. File a Proof of Loss: Submit a signed and sworn Proof of Loss within 60 days of the flood.
3. Documentation: Keep records of damage. Take photographs. Do not throw away damaged items until inspected.
4. Advance payment: You may request a partial advance payment before the full claim is resolved.
5. Dispute process: If you disagree with the claim settlement, you have the right to appeal or seek appraisal.

WAITING PERIOD:
There is a 30-day waiting period from the date of application before flood insurance coverage becomes effective. Exceptions:
- If you are required to purchase flood insurance as a condition of a loan from a federally regulated lender.
- If flood insurance is being renewed with no lapse in coverage.
- During the 13-month period following a map revision that changes your property from a low-risk zone to a high-risk zone.
"""
            },
            {
                "title": "Basement Coverage — Special Rules",
                "text": """
BASEMENT COVERAGE IS EXTREMELY LIMITED under the NFIP Dwelling Form.

WHAT IS COVERED IN BASEMENTS:
1. Foundation walls, anchorage systems, and staircases.
2. Central air conditioners.
3. Electrical outlets, switches, and circuit breaker boxes.
4. Cisterns and the water in them.
5. Fuel tanks and the fuel in them.
6. Furnaces, heat pumps, and water heaters.
7. Sump pumps.
8. Well water tanks and pumps, generators, and solar energy equipment.
9. Unpainted drywall and cement or cinder block walls.
10. Cleanup costs.

WHAT IS NOT COVERED IN BASEMENTS:
- Finished walls, floors, and ceilings in basements.
- Personal property stored in basements.
- Finished living areas in basements.
- Most appliances placed in the basement.

CRITICAL NOTE: Many homeowners finish their basements and store valuable items there, not knowing these improvements and contents are NOT covered by flood insurance. If you have a finished basement, your NFIP policy will not cover the finishing. You should document the reduced coverage this implies.
"""
            },
        ]
    },

    # ============================================================
    # DOCUMENT 2: NFIP SUMMARY OF COVERAGE
    # ============================================================
    {
        "short_name": "nfip_summary_of_coverage",
        "display_name": "NFIP Summary of Coverage — Quick Reference",
        "doc_type": "fema_guidance",
        "source_url": "https://www.fema.gov/flood-insurance",
        "effective_date": "2023-01-01",
        "version": "2023",
        "sections": [
            {
                "title": "What Flood Insurance Covers",
                "text": """
NFIP flood insurance covers physical damage to your property and possessions from flooding.

BUILDING COVERAGE (up to $250,000 for residential):
Covers the physical structure including:
- Electrical and plumbing systems
- HVAC systems (furnaces, water heaters, air conditioners)
- Flooring, walls, ceilings, and foundation
- Built-in appliances (refrigerators, stoves, dishwashers)
- Detached garages

CONTENTS COVERAGE (up to $100,000 for residential):
Covers personal belongings including:
- Furniture, electronics, clothing
- Portable appliances
- Artwork (limited)
- Valuables (limited)

WHAT FLOOD INSURANCE DOES NOT COVER:
- Temporary housing or living expenses while displaced
- Financial losses from business interruption
- Property outside the building (vehicles, landscaping)
- Underground systems and equipment
- Most items in basements

WHO NEEDS FLOOD INSURANCE:
Anyone in a high-risk flood area (Special Flood Hazard Area) with a federally backed mortgage is REQUIRED to have flood insurance. However, floods can happen anywhere — about 25% of flood claims come from properties outside high-risk areas.
"""
            },
            {
                "title": "Flood Zones and Risk Levels",
                "text": """
FEMA uses flood zone designations to indicate risk levels:

HIGH RISK ZONES (Special Flood Hazard Areas - SFHA):
- Zone A: High-risk areas without detailed base flood elevations. 1% annual chance of flooding (100-year flood).
- Zone AE: High-risk areas with detailed base flood elevations. Most common SFHA designation.
- Zone AH: Areas of 1% annual chance shallow flooding (ponding), usually 1-3 feet deep.
- Zone AO: Areas of 1% annual chance shallow flooding (sheet flow), 1-3 feet deep.
- Zone V: Coastal high-risk areas exposed to wave action.
- Zone VE: Coastal high-risk areas with detailed base flood elevations.

MODERATE TO LOW RISK ZONES:
- Zone B and X (shaded): Moderate risk. Annual flooding chance between 0.2% and 1%.
- Zone C and X (unshaded): Minimal risk. Annual flooding chance below 0.2%.
- Zone D: Possible but undetermined flood hazards.

UNDERSTANDING ANNUAL CHANCE:
- 1% annual chance flood = 100-year flood = 26% chance of flooding over a 30-year mortgage
- 0.2% annual chance flood = 500-year flood = 6% chance over 30 years
- Even "low risk" zones flood regularly — about 20% of flood claims come from Zone X properties

IMPORTANCE OF ELEVATION CERTIFICATE:
An Elevation Certificate documents the elevation of your structure relative to the base flood elevation. It is used to:
- Rate flood insurance premiums
- Support appeals of FEMA flood map designations
- Determine if a LOMA (Letter of Map Amendment) is warranted
"""
            },
            {
                "title": "NFIP vs Private Flood Insurance",
                "text": """
NFIP (National Flood Insurance Program):
- Federally backed program run by FEMA
- Maximum coverage: $250,000 building, $100,000 contents
- No additional living expense coverage
- Standardized policy terms
- May be required by mortgage lenders
- 30-day waiting period applies in most cases
- Available in NFIP-participating communities
- Premiums set by FEMA (Risk Rating 2.0 since 2021)

PRIVATE FLOOD INSURANCE:
- Offered by private insurance companies
- Can offer higher coverage limits (important for high-value homes)
- May include additional living expenses coverage
- May have shorter waiting periods
- Rates can be lower OR higher than NFIP depending on property
- May be accepted in lieu of NFIP for federally backed mortgages (with conditions)
- Coverage terms vary significantly by insurer

WHEN TO CONSIDER PRIVATE FLOOD INSURANCE:
- Home value exceeds NFIP building limit of $250,000
- You want additional living expenses coverage
- You have high-value contents
- You are not in a high-risk zone and want competitive pricing
- You need a shorter waiting period

RISK RATING 2.0:
FEMA launched Risk Rating 2.0 in October 2021. This major overhaul:
- Uses a property's specific characteristics and risk factors rather than just flood zone
- Resulted in premium changes: some properties saw decreases, many saw increases
- Eliminates cross-subsidies between low and high risk properties
- Phases in rate changes over time with caps on annual increases
"""
            },
            {
                "title": "Risk Rating 2.0 — How FEMA Prices Your Flood Insurance Premium",
                "text": """
WHAT IS RISK RATING 2.0?
Risk Rating 2.0 is FEMA's updated flood insurance pricing methodology, launched October 1, 2021 for new policies and April 1, 2022 for renewals. It replaced the previous system which based premiums almost entirely on flood zone and elevation.

HOW IT AFFECTS YOUR PREMIUM:
- Premiums are now based on your specific property's flood risk, not just its flood zone
- Factors include: distance to water, type of flooding (coastal, riverine, pluvial), property value, and foundation type
- Properties previously cross-subsidized by low-risk policyholders saw the largest increases
- Some lower-risk properties saw premium decreases under Risk Rating 2.0
- Annual premium increases are capped at 18% per year until reaching full actuarial rate

WHO IS MOST AFFECTED:
- Pre-FIRM buildings (built before flood maps existed) that previously received subsidized rates
- High-value homes where the building replacement cost is now factored into the rate
- Properties with lower elevation certificates that were previously in lower-risk zones

HOW TO MANAGE YOUR RISK RATING 2.0 PREMIUM:
- Obtain an Elevation Certificate — documents your elevation relative to base flood elevation
- Consider a Letter of Map Amendment (LOMA) if your property is incorrectly mapped
- Compare with private flood insurance — private market may offer lower rates for some properties
- Increase your deductible to reduce annual premium
- Mitigation measures (floodproofing, elevating mechanical systems) may reduce your rate
"""
            },
            {
                "title": "Filing a Flood Insurance Claim",
                "text": """
IMMEDIATE STEPS AFTER A FLOOD:
1. Ensure safety — do not return to a flooded home until authorities declare it safe.
2. Contact your insurance agent or company immediately.
3. Document the damage — photograph and video everything before cleanup.
4. Separate damaged from undamaged property.
5. List all damaged or lost items.

IMPORTANT DEADLINES:
- File a Notice of Loss: As soon as possible after the flood.
- File Proof of Loss: Within 60 days of the date of loss. This is a critical deadline — missing it can jeopardize your claim.
- Dispute deadline: Specific timeframes apply for disputes and appeals.

PROOF OF LOSS REQUIREMENTS:
Your Proof of Loss must include:
- Date and cause of loss
- Your interest in the damaged property
- Details of any other insurance coverage
- Estimates for repair or replacement
- Detailed inventory of damaged or destroyed personal property

ADJUSTER PROCESS:
FEMA or your Write-Your-Own (WYO) carrier will assign an adjuster. The adjuster:
- Inspects the damage
- Estimates repair costs
- Prepares a claim report
You may hire a public adjuster at your own expense to represent you.

ADVANCE PAYMENTS:
You can request advance payment before the full claim is settled. This helps with immediate repairs to prevent further damage.

COMMON CLAIM DISPUTES:
- Wind vs water damage attribution (especially after hurricanes)
- Basement item exclusions
- Pre-existing damage claims
- Actual cash value vs replacement cost disputes
"""
            },
        ]
    },

    # ============================================================
    # DOCUMENT 3: HOMEOWNER INSURANCE AND FLOOD
    # ============================================================
    {
        "short_name": "homeowner_flood_gap",
        "display_name": "Homeowner Insurance: Flood Coverage Gaps and Misconceptions",
        "doc_type": "general_guidance",
        "source_url": None,
        "effective_date": "2024-01-01",
        "version": "2024",
        "sections": [
            {
                "title": "What Homeowner Insurance Does NOT Cover",
                "text": """
FLOOD DAMAGE IS EXCLUDED FROM STANDARD HOMEOWNER POLICIES:
Standard homeowner insurance policies (HO-3, HO-5) do NOT cover flood damage. This is one of the most common and costly misconceptions in insurance.

Flood damage is specifically excluded under the standard Insurance Services Office (ISO) homeowner policy form. The exclusion typically reads: "We do not insure for loss caused by: Flood, surface water, waves, tidal water, overflow of a body of water, or spray from any of these..."

WHAT THIS MEANS IN PRACTICE:
- If a river overflows and floods your basement: NOT covered by homeowner insurance
- If heavy rain causes surface water to enter your home: NOT covered by homeowner insurance
- If storm surge from a hurricane inundates your home: NOT covered by homeowner insurance
- If a nearby levee breaks and floods your neighborhood: NOT covered by homeowner insurance

WHAT HOMEOWNER INSURANCE DOES COVER:
- Wind damage, including hurricane wind
- Hail damage
- Fire damage
- Theft and vandalism
- Sudden and accidental water damage from internal sources (burst pipes)
- Lightning strikes
- Falling objects

HURRICANE CLAIMS: THE WIND VS WATER PROBLEM:
After a hurricane, there are often disputes about whether damage was caused by wind (covered by homeowner insurance) or water/flood (covered by flood insurance). This is one of the most contentious areas of insurance claims. You may need both coverages to be fully protected.

SEWER BACKUP:
Standard homeowner policies typically exclude sewer backup and water that backs up through sewers or drains. This is often available as an endorsement (add-on) for an additional premium, typically $50-$150/year.
"""
            },
            {
                "title": "Additional Living Expenses Coverage",
                "text": """
STANDARD HOMEOWNER INSURANCE — ADDITIONAL LIVING EXPENSES (ALE):
Most standard homeowner policies include Coverage D: Additional Living Expenses (also called Loss of Use). This covers:
- Hotel or temporary housing costs
- Increased food costs (restaurant vs cooking at home)
- Storage costs for personal property
- Pet boarding costs
- Other reasonable expenses incurred while your home is uninhabitable

Typical ALE limits: 20-30% of your dwelling coverage (e.g., $60,000-$90,000 on a $300,000 home).
Typical ALE duration: 12-24 months, or until the home is repaired.

FLOOD INSURANCE HAS NO ALE COVERAGE:
The NFIP Standard Flood Insurance Policy does NOT include any additional living expense coverage. If your home is flooded and uninhabitable, you must fund temporary housing entirely on your own, unless you have:
1. A homeowner policy that covers flood (rare — requires special endorsement or private flood policy)
2. A private flood insurance policy with ALE coverage
3. FEMA disaster assistance (available only after a presidential disaster declaration, and limited in amount)

FEMA DISASTER ASSISTANCE:
If the President declares a major disaster, FEMA's Individuals and Households Program (IHP) may provide:
- Rental assistance for temporary housing
- Repair assistance for basic livability
- Other needs assistance for essential personal property

However, FEMA disaster assistance is:
- Not a substitute for insurance
- Only available after a presidential declaration
- Typically much less than full insurance coverage
- Subject to income and need requirements
"""
            },
            {
                "title": "Earthquake Insurance",
                "text": """
EARTHQUAKE DAMAGE IS EXCLUDED FROM STANDARD HOMEOWNER POLICIES:
Like flood, earthquake damage is specifically excluded from standard homeowner insurance policies. You must purchase separate earthquake insurance.

WHERE TO GET EARTHQUAKE INSURANCE:
1. California Earthquake Authority (CEA) — California only, largest earthquake insurer
2. Private insurers — various companies in earthquake-prone states
3. Endorsement to homeowner policy — some insurers offer this

WHAT EARTHQUAKE INSURANCE COVERS:
- Damage to your home's structure
- Personal property damage
- Additional living expenses (in most policies)
- Emergency repairs

WHAT EARTHQUAKE INSURANCE TYPICALLY DOES NOT COVER:
- Vehicles (covered by auto insurance)
- Floods caused by earthquake (tsunami, dam break) — need separate flood insurance
- Land damage (fissures in yard, etc.)
- Pre-existing damage

DEDUCTIBLES:
Earthquake insurance typically has high deductibles expressed as a percentage of coverage (e.g., 10-15% of dwelling coverage). On a $300,000 home, this means a $30,000-$45,000 out-of-pocket expense before insurance pays.

CEA POLICIES (CALIFORNIA):
The California Earthquake Authority offers standardized earthquake insurance policies. Key features:
- Dwelling coverage (required)
- Optional contents coverage
- Optional additional living expenses
- Deductibles: 5%, 10%, 15%, or 20% of dwelling coverage
- Brace and Bolt program for seismic retrofitting discounts
"""
            },
            {
                "title": "Insurance Glossary — Key Terms",
                "text": """
PREMIUM: The amount you pay for insurance coverage, typically annually or monthly.

DEDUCTIBLE: The amount you pay out of pocket before insurance coverage kicks in. Higher deductibles = lower premiums.

COVERAGE LIMIT: The maximum amount your insurer will pay for a covered loss.

ACTUAL CASH VALUE (ACV): Replacement cost minus depreciation. You receive less than it would cost to buy a new item.

REPLACEMENT COST VALUE (RCV): The cost to replace a damaged item with a new one of similar kind and quality, without depreciation deduction.

FLOOD ZONE: FEMA's designation of the flood risk for a specific area based on statistical analysis. Affects insurance requirements and rates.

BASE FLOOD ELEVATION (BFE): The computed elevation to which floodwater is anticipated to rise during a 100-year (1% annual chance) flood event.

SPECIAL FLOOD HAZARD AREA (SFHA): The land that FEMA has determined would be inundated by a 100-year flood event.

ELEVATION CERTIFICATE: A document that provides information about a property's location and its elevation relative to the BFE.

ENDORSEMENT/RIDER: An addition or modification to a standard insurance policy that changes the coverage.

WRITE YOUR OWN (WYO): Private insurance companies that sell and service NFIP flood insurance policies under their own names.

RISK RATING 2.0: FEMA's updated flood insurance pricing methodology launched October 2021, using property-specific data rather than just flood zone.

LOMA: Letter of Map Amendment — a letter from FEMA that officially removes a property from the SFHA based on submitted survey data.

PROOF OF LOSS: A formal statement made by the insured describing the circumstances and amount of a loss, required to file a claim.

SUBROGATION: The right of an insurer to pursue a third party that caused an insurance loss to the insured.
"""
            },
        ]
    },

    # ============================================================
    # DOCUMENT 4: INSURANCE COVERAGE CHECKLIST
    # ============================================================
    {
        "short_name": "coverage_checklist",
        "display_name": "Natural Hazard Insurance Coverage Checklist",
        "doc_type": "general_guidance",
        "source_url": None,
        "effective_date": "2024-01-01",
        "version": "2024",
        "sections": [
            {
                "title": "Flood Coverage Checklist",
                "text": """
FLOOD INSURANCE CHECKLIST — KEY QUESTIONS TO ASK YOUR AGENT:

1. DO YOU HAVE FLOOD INSURANCE?
Standard homeowner insurance does NOT cover flood damage. If you don't have a separate flood insurance policy, you have no flood coverage.

2. IS YOUR POLICY NFIP OR PRIVATE?
NFIP: Max $250K building, $100K contents, no ALE. Backed by federal government.
Private: Higher limits possible, may include ALE, terms vary by insurer.

3. WHAT IS YOUR FLOOD ZONE?
Zone A or AE = high risk (1% annual chance flood)
Zone X = moderate/low risk
Zone V or VE = high risk coastal with wave action

4. WHAT IS YOUR BUILDING COVERAGE AMOUNT?
Should be at least 80% of replacement cost to qualify for replacement cost settlement.
Maximum under NFIP: $250,000.

5. WHAT IS YOUR CONTENTS COVERAGE AMOUNT?
Contents coverage under NFIP: up to $100,000.
Items in basement are NOT covered.
Actual cash value basis (not replacement cost).

6. WHAT IS YOUR DEDUCTIBLE?
Separate deductibles apply to building and contents.
Higher deductible = lower premium.

7. DO YOU HAVE AN ELEVATION CERTIFICATE?
Important for accurate rating, especially in AE zones.
Can reduce premiums if your property is above BFE.

8. ARE YOU COVERED FOR ADDITIONAL LIVING EXPENSES?
NFIP does NOT cover ALE. Private flood may.
If not, plan for out-of-pocket temporary housing costs.

9. WHAT IS THE WAITING PERIOD?
NFIP: 30 days (exceptions apply).
Private: Varies, sometimes shorter.

10. DOES YOUR BASEMENT HAVE FINISHED IMPROVEMENTS?
Finished basement improvements are NOT covered under NFIP.
Contents in basements are NOT covered under NFIP.
"""
            },
            {
                "title": "Multi-Hazard Coverage Review",
                "text": """
COMPLETE NATURAL HAZARD COVERAGE REVIEW:

FLOOD RISK:
☐ Separate flood insurance policy in place
☐ Coverage amount adequate (at least 80% of replacement cost)
☐ Know your flood zone designation
☐ Understand basement limitations
☐ 30-day waiting period noted for future purchases

WIND/HURRICANE RISK:
☐ Homeowner policy covers wind/hurricane damage
☐ Check for separate wind deductible (often higher in coastal areas)
☐ Hurricane season starts June 1 — don't wait to buy coverage
☐ Note that storm surge is flood, not wind — need flood insurance too

EARTHQUAKE RISK:
☐ If in earthquake-prone area (CA, WA, OR, NV, AK, SC, TN, MO, IL, OK), consider earthquake insurance
☐ Homeowner policy does NOT cover earthquake damage
☐ Understand high percentage deductibles (10-15% of dwelling coverage)
☐ Ask about seismic retrofitting discounts

TORNADO/SEVERE WEATHER:
☐ Wind damage covered by standard homeowner insurance
☐ Hail damage covered by standard homeowner insurance
☐ Review deductibles for wind/hail claims
☐ Safe room or storm shelter installation may reduce premiums

WILDFIRE RISK:
☐ Standard homeowner policies generally cover wildfire
☐ In high-risk areas, some insurers are non-renewing — verify coverage
☐ California FAIR Plan as last resort in high-risk areas
☐ Defensible space requirements may affect coverage

OVERALL GAPS TO WATCH:
- "Insurance gap" = uninsured or underinsured losses
- Calculate: (Replacement cost) - (Coverage limits) = your exposure
- Consider umbrella policy for additional liability coverage
- Review coverage annually — values and risks change
"""
            },
        ]
    },

    {
        "short_name": "earthquake_insurance_guide",
    "display_name": "Earthquake Insurance — Coverage, Exclusions, and the CEA",
    "doc_type": "general_guidance",
    "source_url": "https://www.earthquakeauthority.com",
    "effective_date": "2024-01-01",
    "version": "2024",
    "sections": [
        {
            "title": "Why Standard Homeowner Insurance Does Not Cover Earthquakes",
            "text": """
EARTHQUAKE DAMAGE IS EXCLUDED FROM STANDARD HOMEOWNER POLICIES.
This is one of the most misunderstood gaps in residential insurance coverage. A standard HO-3 or HO-5 homeowner policy explicitly excludes earth movement, including earthquakes, tremors, aftershocks, and land shock waves caused by volcanic eruptions.

This exclusion applies even if:
- The earthquake causes a fire (fire following earthquake may be covered separately)
- The earthquake causes a water pipe to burst (resulting water damage may be excluded)
- The earthquake causes your chimney to collapse onto your roof
- The quake occurs thousands of miles away but causes damage

You must purchase a SEPARATE earthquake insurance policy or endorsement to have coverage.

WHO NEEDS EARTHQUAKE INSURANCE:
High-risk states: California, Washington, Oregon, Nevada, Alaska, South Carolina, Tennessee, Missouri, Illinois, Oklahoma (induced seismicity), Utah, Wyoming, Idaho.

Even outside high-risk zones: Large historical quakes have occurred in unexpected areas including the New Madrid Seismic Zone (MO/TN/AR/IL), Charleston SC, and the Pacific Northwest Cascadia Subduction Zone which is capable of a magnitude 9.0+ event.

RULE OF THUMB: If your state has had any recorded seismic activity, earthquake insurance is worth evaluating.
"""
        },
        {
            "title": "California Earthquake Authority (CEA) — The Largest Residential Earthquake Insurer",
            "text": """
THE CALIFORNIA EARTHQUAKE AUTHORITY (CEA) is a publicly managed, privately funded insurer that provides residential earthquake insurance in California. It is the largest provider of residential earthquake insurance in the US.

CEA COVERAGE OPTIONS:
Standard Homeowners Policy (most common):
- Dwelling coverage: Repairs or rebuilds your home (less deductible)
- Personal property: Covers contents (limited — typically $5,000-$200,000)
- Loss of use / Additional Living Expenses (ALE): Pays hotel/rental costs while home is repaired — typically 20% of dwelling coverage for up to 12 months
- Emergency repairs: Up to $1,500 for immediate stabilization

CEA DEDUCTIBLES — CRITICAL TO UNDERSTAND:
CEA deductibles are percentage-based, not flat dollar amounts:
- 5%, 10%, 15%, 20%, or 25% of your dwelling coverage limit
- Example: $500,000 home with 15% deductible = $75,000 out-of-pocket before insurance pays
- Higher deductible = significantly lower premium
- Most homeowners choose 10-15% deductibles

CEA PRICING FACTORS:
1. Location relative to active fault lines
2. Age and construction type of home (wood frame vs. masonry vs. soft-story)
3. Foundation type (bolted vs. unbolted, raised vs. slab)
4. Soil type beneath the structure
5. Year built (post-1980 construction generally safer)
6. Coverage amount and deductible selected

CEA LIMITATIONS:
- Does not cover separate structures (fences, pools, detached garages)
- Does not cover land value or land movement/settling
- Does not cover vehicles (covered by comprehensive auto)
- Contents coverage is limited and excludes certain high-value items
- Waiting period: Typically 10-30 days after policy purchase

NON-CEA EARTHQUAKE INSURANCE IN CALIFORNIA:
Several private insurers offer earthquake coverage outside the CEA framework, sometimes with broader coverage, lower deductibles, or better ALE terms. These include Palomar, GeoVera, Arrowhead, and others. Always compare CEA vs. private market options.
"""
        },
        {
            "title": "Earthquake Insurance Outside California",
            "text": """
COVERAGE OPTIONS BY STATE:

Pacific Northwest (WA, OR):
High risk from the Cascadia Subduction Zone (CSZ), capable of magnitude 9.0+ earthquake and resulting tsunami. Many major insurers offer earthquake endorsements. The CSZ has not ruptured in over 300 years — the next major event is considered overdue by geologists. Premiums are moderate but coverage is essential. Look for insurers familiar with CSZ exposure.

Oklahoma / Induced Seismicity States:
Oklahoma experienced a dramatic increase in seismic activity from 2010-2017 due to wastewater injection from oil and gas operations. Activity has since decreased but remains elevated. Standard earthquake endorsements available. Premiums remain relatively low due to lower magnitude events typical of induced seismicity.

New Madrid Seismic Zone (NMSZ):
Covers parts of Missouri, Tennessee, Arkansas, Illinois, Kentucky, Indiana, Mississippi. The NMSZ produced the largest historical earthquakes in the contiguous US (1811-1812, estimated M7.5-8.0). Many homeowners in these states are uninsured against earthquake. Insurance is available and relatively affordable given the long recurrence interval.

Alaska:
Highest seismic risk state by frequency and magnitude. Earthquake coverage essential. CEA does not operate in Alaska — coverage available through private insurers. Premiums reflect very high risk. The 1964 Good Friday earthquake (M9.2) remains the second-largest recorded earthquake in history.

COVERAGE STRUCTURE OUTSIDE CALIFORNIA:
Most non-California earthquake policies follow similar structure:
- Percentage deductibles (5-20% of dwelling coverage)
- Contents coverage (sublimit)
- ALE / Loss of use coverage
- Separate structures (may or may not be included)

WHAT IS NOT COVERED BY EARTHQUAKE INSURANCE (UNIVERSALLY):
1. Vehicles — use comprehensive auto coverage
2. Land and soil — land value, sinkholes, soil liquefaction damage to land itself
3. Flood or tsunami — even if caused by earthquake (needs separate flood policy)
4. Pre-existing damage or deferred maintenance
5. Cash, jewelry above sublimits, collectibles (need scheduled items)
6. Business interruption (needs commercial policy)
"""
        },
        {
            "title": "Seismic Retrofitting and Premium Discounts",
            "text": """
SEISMIC RETROFITTING can both reduce physical damage AND lower your insurance premium.

TYPES OF RETROFITTING:
Cripple Wall Bracing (Brace + Bolt):
- Most common retrofit for older California homes
- Braces the cripple wall (short wood-framed wall between foundation and first floor)
- California's Earthquake Brace + Bolt (EBB) program offers rebates up to $3,000
- Cost: $3,000 - $7,000 typically

Foundation Bolting:
- Bolts the wooden sill plate to the concrete foundation
- Prevents home from sliding off foundation
- Often done in combination with cripple wall bracing

Soft-Story Retrofitting:
- Addresses multi-unit buildings with open ground floor (parking, etc.)
- High-priority risk — upper floors can collapse onto lower level
- Los Angeles and San Francisco have mandatory soft-story retrofit ordinances

INSURANCE DISCOUNTS FOR RETROFITTING:
CEA offers discounts for:
- Homes with completed Earthquake Brace + Bolt retrofits
- Post-1980 construction (built to modern codes)
- Properties with engineered foundations
- Wood-frame construction (vs. masonry, which performs poorly in earthquakes)

DOCUMENTATION: Always get a permit for seismic work and keep records. Provide retrofit documentation to your insurer to claim discounts.

COST-BENEFIT ANALYSIS:
Average retrofit cost: $5,000-$15,000
Average premium savings: $200-$800/year
Payback period: 6-75 years depending on costs and risk level
But primary benefit is damage reduction: retrofitted homes sustain significantly less structural damage in moderate quakes (M5.5-6.5).
"""
        },
        {
            "title": "Filing an Earthquake Claim",
            "text": """
IMMEDIATELY AFTER AN EARTHQUAKE:
1. Ensure safety first — check for gas leaks, structural instability, fire hazards
2. Document everything immediately with photos/video before any cleanup
3. Make emergency repairs to prevent further damage (keep all receipts)
4. Contact your insurer or CEA as soon as possible — don't wait
5. Do not dispose of any damaged items until adjuster inspection

CLAIM PROCESS:
- Report within 30-60 days (varies by policy — check your declarations page)
- CEA assigns an adjuster, typically within 7-14 business days after major events
- After large earthquakes, adjusters may be backlogged — document everything in writing

IMPORTANT CLAIM ISSUES:
Aftershocks and separate claims:
Policy language varies on whether aftershocks are part of the same event or a new claim. Read your policy carefully — a large aftershock days later may be a separate claim with a separate deductible.

Pre-existing damage vs. earthquake damage:
Insurers will look for evidence that damage existed before the earthquake. Document your home's condition annually with photos.

Matching and cosmetic damage:
If one wall is damaged, does the insurer cover replacing all walls for matching? Earthquake policies are generally less favorable on matching issues than homeowner policies.

ALE/Loss of Use disputes:
If your home is habitable but damaged, you may not qualify for ALE even if living there is uncomfortable. "Uninhabitable" has a specific meaning — understand your policy's definition before assuming ALE coverage.

APPEAL PROCESS:
If you disagree with a claim settlement:
- CEA has a formal dispute resolution process
- Consider hiring a public adjuster (paid a percentage of settlement, typically 5-15%)
- California Department of Insurance handles complaints
- Last resort: appraisal or litigation
"""
        },
    ]
},

    {
    "short_name": "wildfire_home_insurance",
    "display_name": "Wildfire and Home Insurance — Coverage, FAIR Plan, and Defensible Space",
    "doc_type": "general_guidance",
    "source_url": "https://www.insurance.ca.gov/01-consumers/105-type/95-guides/03-res/wildfire-guide.cfm",
    "effective_date": "2024-01-01",
    "version": "2024",
    "sections": [
        {
            "title": "Wildfire Coverage Under Standard Homeowner Policies",
            "text": """
GOOD NEWS: Unlike flood and earthquake, WILDFIRE DAMAGE IS COVERED under most standard homeowner insurance policies (HO-3, HO-5).

WHAT STANDARD POLICIES COVER FOR WILDFIRE:
- Dwelling: Rebuilding/repairing your home
- Other structures: Fences, detached garages, sheds
- Personal property: Contents destroyed by fire or smoke
- Additional Living Expenses (ALE): Hotel, meals, rental costs while displaced
- Debris removal: Clearing burned debris is typically covered (may have sublimits)
- Landscaping: Some policies cover trees and shrubs up to a sublimit

SMOKE DAMAGE:
Smoke damage from wildfires is covered even if flames never touched your property. This is an important and often overlooked coverage — smoke can make a home uninhabitable and cause tens of thousands in damage.

EXTENDED REPLACEMENT COST vs. ACTUAL CASH VALUE:
After a wildfire, reconstruction costs typically spike dramatically due to:
- High demand for contractors in disaster areas
- Material shortages
- Higher labor costs during rebuilding surge

If you have standard Replacement Cost Value (RCV) coverage: You're covered up to your policy limit at current rebuild costs.
If you have Extended Replacement Cost (ERC): Covers 20-50% above your policy limit to account for cost spikes.
If you have Guaranteed Replacement Cost (GRC): Covers full rebuild regardless of cost (rare, premium product).
If you have Actual Cash Value (ACV): You receive replacement cost minus depreciation — often severely under-compensates after a fire.

CRITICAL: Many homeowners in wildfire-prone areas are UNDERINSURED because:
1. They haven't updated coverage to reflect rising construction costs
2. They don't have extended/guaranteed replacement cost coverage
3. Their policy limits were set years ago before significant cost inflation
"""
        },
        {
            "title": "The Insurance Non-Renewal Crisis in High-Risk Areas",
            "text": """
THE CALIFORNIA WILDFIRE INSURANCE CRISIS:
Since 2017, many major insurers have reduced or eliminated coverage in California's high fire risk areas.

WHAT IS HAPPENING:
- State Farm non-renewed ~72,000 California policies in 2023
- Allstate stopped writing new homeowner policies in California in 2022
- Farmers, USAA, and others have restricted coverage in high-risk areas
- Insurers cite unsustainable losses from Camp Fire, Tubbs Fire, and other recent events

WHY INSURERS ARE PULLING BACK:
1. California historically regulated rate increases below actual loss trends
2. Reinsurance costs have spiked globally after consecutive years of large wildfire losses
3. Climate-driven expansion of wildfire seasons and severity
4. Catastrophic model uncertainty — standard actuarial models struggle with tail risk

IMPACT ON HOMEOWNERS:
- Policy non-renewals with 30-75 days notice
- Significantly higher premiums for remaining coverage
- Forced into the California FAIR Plan (see below)
- Some homeowners cannot sell because buyers can't get insurable coverage

OTHER HIGH-RISK STATES EXPERIENCING SIMILAR ISSUES:
Colorado, Oregon, Washington, Texas (certain areas), Florida (also hurricane-driven).

WHAT TO DO IF NON-RENEWED:
1. Request a detailed reason for non-renewal in writing
2. Shop the surplus lines / non-admitted market (excess and surplus lines insurers)
3. Consult an independent broker familiar with high-risk properties
4. Explore the California FAIR Plan as a last resort
5. File a complaint with the California Department of Insurance if you believe non-renewal is improper
"""
        },
        {
            "title": "California FAIR Plan — Coverage of Last Resort",
            "text": """
THE CALIFORNIA FAIR PLAN (California Fair Access to Insurance Requirements) provides basic fire insurance to homeowners who cannot obtain coverage in the standard market.

WHAT THE FAIR PLAN COVERS:
- Fire, lightning, internal explosion — basic peril coverage only
- Smoke damage
- Vandalism and malicious mischief (optional)
- Extended coverage for wind, hail, explosion, vehicle damage (optional endorsement)

WHAT THE FAIR PLAN DOES NOT COVER:
- Theft
- Liability (critical gap — must purchase separately)
- Water damage / flood
- Earthquake
- Loss of use / Additional Living Expenses (requires separate Difference in Conditions policy)
- Personal property (requires separate coverage)

THE FAIR PLAN + DIFFERENCE IN CONDITIONS (DIC) POLICY:
Since the FAIR Plan is bare-bones, most advisors recommend combining it with a Difference in Conditions (DIC) policy, which fills the gaps:
- DIC covers perils not in FAIR Plan (liability, theft, water damage, ALE)
- Combined FAIR + DIC can approximate a standard HO-3 policy
- Cost: typically $1,000-$3,000+ per year for the combination

FAIR PLAN COVERAGE LIMITS:
As of 2024, California FAIR Plan maximum limits:
- Residential: Up to $3 million per structure
- Commercial: Higher limits available

FAIR PLAN PRICING:
Premiums are based on risk and are often significantly higher than standard market. They are not regulated the same way as admitted market insurers. Expect 2-5x standard market rates in high-risk areas.

IMPORTANT: The FAIR Plan is a shared market mechanism — losses are spread across all admitted California insurers. It is not a government subsidy program.
"""
        },
        {
            "title": "Defensible Space — Requirements and Insurance Implications",
            "text": """
DEFENSIBLE SPACE is the buffer zone between a building and vegetation/combustible materials that can fuel a wildfire. It is both a legal requirement in California and a key factor in insurance availability and pricing.

CALIFORNIA DEFENSIBLE SPACE REQUIREMENTS (PRC 4291):
Zone 1 — 0 to 30 feet from structure:
- Remove all dead plant material
- Remove branches within 10 feet of chimney
- Remove branches that hang over roof
- Keep grass short (under 4 inches)
- Space plants and shrubs (no "fire ladder" connection from ground to canopy)
- Remove all flammable material within 5 feet of structure (mulch, wood piles)

Zone 2 — 30 to 100 feet from structure:
- Reduce fuel volume by spacing plants
- Remove dead plant material throughout
- Mow grass regularly
- Space trees so canopies don't touch
- Remove branches within 6 feet of ground on single trees

100+ feet: Comply with local ordinances (some high-risk areas require 200-foot clearance)

INSURANCE IMPLICATIONS:
Many insurers now conduct wildfire risk assessments that include:
- Roof material (Class A fire-rated = best; wood shake = non-insurable in many areas)
- Proximity to wildland-urban interface
- Defensible space compliance
- Ember-resistant vents and eaves
- Access for fire engines
- Distance to fire station / hydrant

INSURANCE DISCOUNTS FOR MITIGATION:
IBHS Wildfire Prepared Home designation can reduce premiums 5-30%.
Fortified Home certification (hail/wind hardening) also helps in some states.

Specific improvements that may reduce premiums:
- Class A fire-rated roof replacement
- Enclosed eaves (blocks ember intrusion)
- Multi-pane or tempered glass windows
- Ember-resistant vents
- Non-combustible siding (fiber cement, stucco, brick)
- Removing wood decking / replacing with composite or concrete
"""
        },
        {
            "title": "Wildfire Claims — What to Expect",
            "text": """
BEFORE WILDFIRE SEASON:
- Create a home inventory (photos, video, serial numbers) stored off-site or in cloud
- Know your policy limits and ALE coverage duration
- Have your declarations page accessible from outside the home
- Understand your deductible amounts

DURING EVACUATION:
- Take your declarations page, policy number, and insurer contact information
- Document the home condition immediately before leaving (video walkthrough)
- Save all evacuation-related receipts — hotel, meals, pet boarding are often covered under ALE

AFTER THE FIRE:
1. Contact your insurer immediately — don't wait for the area to reopen
2. ALE begins from the date of the loss — start the clock
3. Do NOT sign over rights to contractors or public adjusters without understanding the documents
4. Do NOT accept a quick settlement without getting an independent estimate
5. Debris removal: Coordinate with insurer — public debris removal programs may affect your claim

LOSS OF USE / ALE NUANCES:
ALE pays for the increase in living costs above your normal expenses:
- Hotel: Typically covered at comparable standard (not luxury)
- Meals: The increase above what you'd normally spend on food
- Storage: If you rescued belongings and need to store them
- Pet boarding: Often covered
- Duration: Until home is repaired or rebuilt, or ALE limit is exhausted — whichever comes first

ALE DURATION ISSUES AFTER MAJOR DISASTERS:
After Camp Fire and other large events, rebuild times stretched to 3-5 years. Many policies have 12-24 month ALE limits. Homeowners who exhausted ALE before rebuild completion faced severe financial hardship. Verify your ALE duration limit and consider extended ALE coverage.

CALIFORNIA INSURANCE COMMISSIONER PROTECTIONS:
After a declared state of emergency in California:
- Insurers must offer at least 12 months ALE (increased to 24 months for state-declared disasters)
- Insurers cannot require itemized inventory for contents losses below a threshold
- Extended time to file claims
- Anti-concurrent causation clause limitations
"""
        },
    ]
},

    {
    "short_name": "wind_hurricane_insurance",
    "display_name": "Wind and Hurricane Insurance — Named Storm Deductibles, ALE, and Coverage",
    "doc_type": "general_guidance",
    "source_url": "https://www.iii.org/article/hurricane-and-windstorm-insurance",
    "effective_date": "2024-01-01",
    "version": "2024",
    "sections": [
        {
            "title": "Wind Coverage in Standard Homeowner Policies",
            "text": """
WIND DAMAGE IS GENERALLY COVERED under standard homeowner policies (HO-3, HO-5) as a named peril or under open-peril coverage. However, there are critical exceptions and nuances — especially in coastal and hurricane-prone areas.

WHAT IS COVERED:
- Wind damage to roof, siding, windows, and structure
- Hail damage
- Tornadoes (wind is wind — same coverage)
- Wind-driven rain that enters through a wind-damaged opening
- Debris removal
- ALE if home is uninhabitable
- Temporary repairs to prevent further damage (keep receipts)

WHAT IS NOT COVERED:
- Flood or storm surge (even from a hurricane — needs separate flood policy)
- Wind-driven rain that enters through a pre-existing opening (maintenance issue)
- Damage from trees/limbs on neighbor's property unless negligence is proven

THE CRITICAL STORM SURGE PROBLEM:
In hurricanes, the majority of property damage is often from storm surge (flooding from ocean water pushed inland by wind), NOT from wind directly. Example from Hurricane Katrina: ~80% of New Orleans damage was storm surge flooding, yet many homeowners had only wind insurance and no flood policy. This "wind vs. water" dispute is one of the most contentious areas of hurricane claims.

RULE: Always carry BOTH wind coverage (homeowner) AND flood coverage (NFIP or private) in hurricane-prone areas.
"""
        },
        {
            "title": "Named Storm and Hurricane Deductibles",
            "text": """
NAMED STORM DEDUCTIBLES are one of the most important — and misunderstood — features of coastal homeowner policies.

WHAT IS A NAMED STORM DEDUCTIBLE:
A separate, higher deductible that applies specifically when damage is caused by a named tropical storm or hurricane. Unlike standard flat deductibles ($1,000-$5,000), named storm deductibles are typically PERCENTAGE-BASED.

TYPICAL NAMED STORM DEDUCTIBLE AMOUNTS:
- 1% of insured value: $500,000 home = $5,000 deductible
- 2% of insured value: $500,000 home = $10,000 deductible
- 5% of insured value: $500,000 home = $25,000 deductible
- 10% of insured value: $500,000 home = $50,000 deductible

Many coastal homeowners are shocked to discover their deductible is not $1,000 but $25,000+ after a hurricane.

WHEN NAMED STORM DEDUCTIBLE APPLIES:
Varies by policy — read your declarations carefully:
- "Hurricane deductible": Only applies when storm is classified as hurricane (Category 1+)
- "Named storm deductible": Applies to any named tropical storm, including tropical storms below hurricane strength
- "Wind deductible": Applies to ALL wind events year-round regardless of cause

STATES WITH MANDATORY DEDUCTIBLE DISCLOSURE:
Connecticut, Delaware, Florida, Georgia, Hawaii, Louisiana, Maine, Maryland, Massachusetts, Mississippi, New Jersey, New York, North Carolina, Rhode Island, South Carolina, Texas, Virginia, and Washington DC all have regulations around named storm deductibles.

FLORIDA SPECIFIC:
Florida law allows hurricane deductibles of $500, 2%, 5%, or 10% of Coverage A (dwelling). The deductible applies per-season (once per hurricane season) rather than per-storm, which can be favorable if multiple storms hit.

HOW TO MINIMIZE NAMED STORM DEDUCTIBLE EXPOSURE:
1. Choose a lower percentage deductible (higher premium)
2. Ensure sufficient dwelling coverage — higher coverage = higher deductible in dollars
3. Consider hurricane deductible buy-down endorsements (available in some markets)
4. Document pre-storm condition meticulously — disputes over what was pre-existing vs. storm-caused
"""
        },
        {
            "title": "Wind Insurance in Coastal States — Residual Markets",
            "text": """
In many coastal states, private insurers have pulled back from writing wind coverage due to hurricane exposure. State-run residual market mechanisms fill the gap.

FLORIDA — Citizens Property Insurance Corporation:
Florida Citizens is the insurer of last resort and the largest property insurer in Florida. It was designed as temporary coverage when private market unavailable, but grew to over 1.4 million policies during market disruption. Recent reforms aim to depopulate Citizens and return policies to private market.

Citizens provides: Dwelling, contents, liability, wind coverage.
Limitations: Coverage limited to home value (no more than $700,000 residential in some areas), surcharges if private market is available at less than 15% more than Citizens rate.

TEXAS — Texas Windstorm Insurance Association (TWIA):
Covers first-tier coastal counties and parts of Harris County for wind and hail. Excludes flood. Provides coverage when private market unavailable. Important for Gulf Coast Texas homeowners.

NORTH CAROLINA — North Carolina Insurance Underwriting Association (Beach Plan):
Covers wind and hail in NC's 18 coastal counties. Private market often unavailable or prohibitively expensive in beachfront areas.

SOUTH CAROLINA, LOUISIANA, MISSISSIPPI, ALABAMA, GEORGIA:
Each has similar residual market mechanisms for coastal wind coverage.

KEY ISSUES WITH RESIDUAL MARKET COVERAGE:
1. Assessment risk: After a major hurricane, assessments can be levied on all insurance policyholders in the state to cover deficits
2. Coverage limits may be below full replacement cost
3. Renewal and policy changes can be complex
4. Consider residual market as a bridge — work to return to private market when possible
"""
        },
        {
            "title": "Additional Living Expenses (ALE) After a Hurricane",
            "text": """
ALE (Additional Living Expenses) or Loss of Use coverage pays for increased costs of living while your home is being repaired or rebuilt after a covered loss. This is a critical but often misunderstood benefit.

WHAT ALE COVERS:
- Hotel or rental housing (comparable to your home — not a luxury upgrade, but not substandard)
- Increased food costs (the amount above your normal food budget)
- Laundry if your machines are inaccessible
- Storage for salvaged belongings
- Pet boarding if your temporary housing doesn't allow pets
- Extra commuting costs if temporary housing is farther from work

WHAT ALE DOES NOT COVER:
- Your regular living expenses (mortgage, normal food budget, utilities)
- Expenses incurred before the loss date
- Second home or vacation home (you need somewhere to go)
- Home that is habitable but inconvenient

ALE LIMITS AND DURATION:
Standard policies: 20-30% of Coverage A (dwelling) as the ALE limit
Example: $400,000 home with 20% ALE = $80,000 maximum ALE benefit
Duration: Until home is repaired/rebuilt OR limit exhausted — whichever comes first

AFTER MAJOR HURRICANES:
Post-Katrina and post-Harvey rebuild times stretched 2-5 years in severely damaged areas. Many homeowners exhausted their ALE limits before their homes were ready. Key issues:
1. Contractor shortages and price gouging extend timelines
2. Permitting backlogs in disaster zones
3. Supply chain disruptions

RECOMMENDATIONS:
- Choose policies with at least 24 months ALE coverage
- Verify ALE limit is 25-30% of dwelling coverage (not just 10-15%)
- Some carriers offer unlimited ALE duration — worth the premium in hurricane zones
- Document all ALE expenses meticulously — insurers can challenge claims

FAIR RENTAL VALUE ALTERNATIVE:
If you own a rental property that is made uninhabitable, fair rental value coverage compensates you for lost rental income during the repair period. This is different from ALE and applies to investment properties.
"""
        },
        {
            "title": "Hurricane Preparedness and Claims Documentation",
            "text": """
PRE-HURRICANE SEASON PREPARATION (Annual):
- Update home inventory — video walkthrough of every room, every item
- Photograph exterior from all four sides and roof if accessible
- Store documentation offsite (cloud storage, safe deposit box)
- Review policy limits — are they keeping pace with construction cost inflation?
- Confirm your flood insurance is in force (30-day waiting period means you cannot buy it when a storm is approaching)
- Verify named storm deductible amount on declarations page

WHEN A STORM IS APPROACHING:
- Do NOT wait until storm is imminent to buy flood insurance — 30-day waiting period applies
- Board up openings, document that you did so (photos)
- Move valuables to upper floors away from potential flooding
- Have your insurer's claim number readily accessible

AFTER THE STORM — CLAIMS PROCESS:
Day 1-3:
- Document all damage before any cleanup with extensive photos and video
- Make emergency/temporary repairs to prevent further damage (tarps on roof, board broken windows) — keep all receipts
- Do NOT make permanent repairs until adjuster has inspected unless dangerous

Day 3-14:
- File claim promptly — do not delay
- Get multiple contractor estimates before signing anything
- Be wary of contractors soliciting door-to-door in disaster areas (assignment of benefits fraud risk)

ASSIGNMENT OF BENEFITS (AOB) WARNING:
Assignment of Benefits is a contract that transfers your insurance claim rights to a contractor. Problems:
- Contractor may inflate claim or sue your insurer on your behalf without your knowledge
- Florida has had major AOB abuse problems leading to insurance market instability
- Never sign an AOB without consulting with your insurer or an attorney first
- Some states have reformed AOB laws — know your state's rules

WIND VS. WATER DISPUTES:
After hurricanes, insurers may dispute whether damage was caused by wind (covered) or flood/storm surge (not covered under homeowner policy). To protect yourself:
1. Document damage immediately before any water recedes
2. Get an independent engineering report if you believe wind caused structural damage
3. Note high-water marks separately from structural damage
4. Understand that proving the sequence of wind damage vs. water damage is your burden — document everything
"""
        },
    ]
},

    {
    "short_name": "private_flood_vs_nfip",
    "display_name": "Private Flood Insurance vs NFIP — Detailed Comparison",
    "doc_type": "general_guidance",
    "source_url": "https://www.fema.gov/flood-insurance",
    "effective_date": "2024-01-01",
    "version": "2024",
    "sections": [
        {
            "title": "NFIP Overview and Limitations",
            "text": """
THE NATIONAL FLOOD INSURANCE PROGRAM (NFIP):
The NFIP was created by Congress in 1968 after private insurers largely withdrew from the flood insurance market following a series of catastrophic flood events. It is administered by FEMA and operates as a federal program with private Write-Your-Own (WYO) insurers selling and servicing policies on FEMA's behalf.

NFIP COVERAGE LIMITS (as of 2024):
- Residential building: Maximum $250,000
- Residential contents: Maximum $100,000 (separate policy)
- Non-residential building: Maximum $500,000
- Non-residential contents: Maximum $500,000

NFIP STRUCTURAL LIMITATIONS:
1. Coverage caps: $250,000 building / $100,000 contents is often insufficient for higher-value homes. A $600,000 home is underinsured by $350,000 under NFIP maximum.

2. No Additional Living Expenses (ALE): NFIP does NOT cover your hotel or rental costs while your home is repaired. This is a major gap — displacement after flood can last months to years.

3. No loss of use: Business interruption, lost rental income excluded.

4. Contents on actual cash value basis: Unlike buildings (replacement cost), contents are paid at depreciated value — significantly less than replacement cost.

5. Basement limitations: Building coverage in basements extremely limited. Contents in basement NOT covered.

6. 30-day waiting period: You cannot buy NFIP flood insurance when a storm is approaching (with limited exceptions for purchase during loan closing).

7. NFIP financial condition: The program has historically run significant deficits after major flood events (Katrina: ~$16B borrowed, Sandy: ~$8B borrowed, Harvey: significant additional debt). Program has been repeatedly reauthorized by Congress with ongoing solvency debates.

RISK RATING 2.0:
FEMA overhauled NFIP pricing in October 2021 with Risk Rating 2.0:
- Moves away from flood zone maps as primary rating factor
- Uses property-specific characteristics (distance to water, elevation, structure type)
- Results: Many properties saw premium increases; some saw decreases
- Grandfathering eliminated for new policy purchases
- Annual increases capped at 18% per year until full actuarial rate is reached
"""
        },
        {
            "title": "Private Flood Insurance — When It Beats NFIP",
            "text": """
PRIVATE FLOOD INSURANCE has grown significantly since 2016 when regulatory changes made it easier for lenders to accept private flood policies as alternatives to NFIP for federally backed mortgages.

KEY ADVANTAGES OF PRIVATE FLOOD:

1. HIGHER COVERAGE LIMITS:
Private insurers routinely offer $1M-$5M+ in building coverage and matching contents limits. Essential for homes worth more than $250,000.

2. ADDITIONAL LIVING EXPENSES (ALE):
Most private flood policies include ALE coverage — typically 10-20% of building coverage. This is the single biggest gap in NFIP that private insurance fills.

3. REPLACEMENT COST ON CONTENTS:
Private policies often provide replacement cost value (RCV) for contents rather than NFIP's actual cash value (ACV).

4. SHORTER WAITING PERIODS:
Many private flood insurers offer 10-14 day waiting periods vs. NFIP's 30 days.

5. COMPETITIVE PRICING:
In lower-risk zones (Zone X, moderate risk), private insurers can often beat NFIP rates by 20-40% because they price more precisely to individual property risk.

6. BROADER COVERAGE:
Some private policies cover temporary structures, additional structures, landscaping, and pool enclosures that NFIP excludes.

7. LOSS OF USE / BUSINESS INTERRUPTION:
Commercial private flood policies often include business interruption coverage.

WHEN NFIP STILL WINS:

1. HIGH-RISK ZONES (AE, VE):
In the highest-risk zones, private insurers may not compete on price or may not write coverage at all. NFIP remains the primary option.

2. FEDERAL BACKING:
NFIP is backed by the US Treasury — it will pay claims even after catastrophic events. Private insurers can become insolvent.

3. SUBSIDIZED PROPERTIES:
Pre-FIRM properties and grandfathered rates may still be significantly below actuarial cost under NFIP even post-Risk Rating 2.0. Private market will price these at full actuarial rates.

4. MORTGAGE REQUIREMENTS:
Some lenders specifically require NFIP. Verify your lender's requirements before switching.
"""
        },
        {
            "title": "Private Flood Insurance — Key Providers and Market",
            "text": """
THE PRIVATE FLOOD MARKET has expanded significantly. Key segments:

EXCESS FLOOD COVERAGE (layered above NFIP):
Many homeowners use NFIP for the base layer ($250K building) and add a private excess flood policy above that. This is often the most efficient structure for high-value properties:
- NFIP: First $250,000 of building loss
- Private excess: $250,001 to $1M+ of building loss

STANDALONE PRIVATE FLOOD:
Replaces NFIP entirely. Growing market with providers including:
- Palomar Specialty Insurance
- Neptune Flood Insurance
- Selective Insurance
- Wright Flood (also a WYO NFIP servicing company)
- Chubb (high-net-worth market)
- PURE Insurance (high-net-worth market)

SURPLUS LINES MARKET:
For properties that standard admitted carriers won't cover, surplus lines (non-admitted) insurers provide coverage with different regulatory treatment. Lloyd's of London syndicates are active in this market.

KEY DIFFERENCES — ADMITTED vs. NON-ADMITTED:
Admitted insurer:
- Subject to state insurance regulations
- Protected by state guaranty fund if insurer becomes insolvent
- Rates are approved by state insurance department

Non-admitted / surplus lines insurer:
- NOT protected by state guaranty fund
- Less regulatory oversight — more flexible but less consumer protection
- Must be financially strong — check AM Best ratings (A- or better recommended)

CATASTROPHE BONDS (CAT BONDS) — HOW THEY AFFECT YOUR INSURANCE:
Cat bonds are insurance-linked securities that transfer catastrophic risk from insurers and reinsurers to capital markets investors. They matter to you because:

1. THEY MAKE FLOOD/WIND INSURANCE POSSIBLE:
Without cat bonds and reinsurance, private insurers could not absorb the tail risk of major hurricanes and floods. Cat bonds allow insurers to offload peak risk to investors who receive above-market returns if no catastrophe occurs, or lose principal if a defined catastrophe trigger occurs.

2. THEY AFFECT PRICING:
When cat bond markets are tight (high demand, low yield spreads), reinsurance is cheaper and insurer pricing can moderate. When spreads widen after major events (2017 Irma/Maria/Harvey, 2022 Ian), reinsurance costs spike and retail premiums follow 12-24 months later.

3. BASIS RISK PROBLEM:
Some cat bonds use index triggers (PERILS, PCS industry loss indices) rather than actual insurer losses. If industry losses are high but a specific insurer's losses are lower than the index (basis risk), the insurer may not recover via the cat bond even after a major event.

4. THE 2022-2023 REINSURANCE CRUNCH:
Following Hurricane Ian (2022, ~$60B insured loss), reinsurance capacity tightened significantly. Cat bond spreads widened. This translated into dramatic retail premium increases in Florida and other hurricane-exposed markets, with some homeowners seeing 50-100% premium increases. Cat bond market has since stabilized as capacity returned.
"""
        },
        {
            "title": "How to Decide Between NFIP and Private Flood",
            "text": """
DECISION FRAMEWORK:

STEP 1 — WHAT IS YOUR FLOOD ZONE?
- Zone VE or AE (high risk, coastal): Private market may be limited or expensive. Start with NFIP, ask about excess coverage.
- Zone AE (high risk, inland): Compare NFIP vs. private carefully. Private can be competitive.
- Zone X (moderate or minimal risk): Private market often 20-40% cheaper than NFIP. Strongly consider private.
- Zone D (undetermined): Private market may be best option — NFIP pricing uncertain.

STEP 2 — WHAT IS YOUR HOME VALUE?
- Under $200,000: NFIP likely sufficient. Focus on contents coverage decision.
- $200,000 - $400,000: NFIP base + excess private layer often optimal.
- Over $400,000: Private standalone or NFIP + excess almost certainly needed. NFIP cap leaves you significantly underinsured.

STEP 3 — DO YOU NEED ALE COVERAGE?
If displacement would be financially devastating (renting during repairs, no family to stay with), ALE coverage is essential. NFIP doesn't provide it. Private flood does. This alone may justify private flood for many homeowners.

STEP 4 — WHAT ARE YOUR CONTENTS WORTH?
NFIP contents: Actual cash value, max $100K.
Private flood contents: Often replacement cost value with higher limits.
If you have significant contents value, private coverage is likely superior.

STEP 5 — MORTGAGE REQUIREMENTS:
Verify your lender accepts private flood. Most federally backed mortgages (Fannie Mae, Freddie Mac, FHA, VA) now accept private flood that meets certain standards. Get lender confirmation in writing before canceling NFIP.

COST COMPARISON PROCESS:
1. Get your current NFIP declarations page
2. Note: coverage amounts, deductibles, annual premium, flood zone
3. Request private quotes from 2-3 providers (Neptune, Palomar, your current insurer's private flood option)
4. Compare: premium, ALE availability, contents basis (RCV vs ACV), waiting period, financial strength

RED FLAGS IN PRIVATE FLOOD POLICIES:
- Non-admitted insurer with weak AM Best rating (below A-)
- No ALE coverage (defeats a main advantage over NFIP)
- Exclusions for "gradual damage" that could be stretched to cover storm flooding
- Anti-concurrent causation clause that excludes losses when multiple perils are present
- Very short claims filing deadlines
"""
        },
    ]
},

    {
    "short_name": "catastrophe_bonds_insurance_markets",
    "display_name": "Catastrophe Bonds, Reinsurance, and the Insurance Market Cycle",
    "doc_type": "general_guidance",
    "source_url": "https://www.artemis.bm",
    "effective_date": "2024-01-01",
    "version": "2024",
    "sections": [
        {
            "title": "What Are Catastrophe Bonds and Why Do They Exist",
            "text": """
CATASTROPHE BONDS (CAT BONDS) are insurance-linked securities (ILS) that transfer catastrophic insurance risk from insurers and reinsurers to capital market investors.

THE BASIC MECHANISM:
1. An insurer or reinsurer (the "sponsor") wants to transfer the risk of a catastrophic event (e.g., a major hurricane causing $50B+ in US losses)
2. They create a special purpose vehicle (SPV) that issues bonds to investors
3. Investors pay principal into the SPV (e.g., $500M)
4. The principal is invested in safe assets (US Treasuries)
5. If NO catastrophe trigger occurs: Investors receive their principal back plus a coupon (spread above LIBOR/SOFR, typically 300-1500+ basis points)
6. If a catastrophe trigger DOES occur: The principal is fully or partially lost — transferred to the insurer to pay claims

WHY CAT BONDS EXIST — LIMITS OF TRADITIONAL REINSURANCE:
Traditional reinsurance (where large insurers buy coverage from reinsurers like Munich Re, Swiss Re, Hannover Re) has limited capacity for truly catastrophic events. A single major hurricane can generate $50-100B+ in insured losses — beyond what the reinsurance market can easily absorb.

Cat bonds allow catastrophe risk to be transferred to:
- Pension funds seeking diversification (cat bond returns are largely uncorrelated with equity/bond markets)
- Hedge funds
- Insurance-linked securities (ILS) funds
- Individual investors (indirectly through ILS funds)

MARKET SIZE:
The cat bond and ILS market has grown from near-zero in the mid-1990s to approximately $45-50 billion outstanding as of 2024, making it a meaningful supplement to traditional reinsurance capacity.
"""
        },
        {
            "title": "Cat Bond Triggers — How They Work",
            "text": """
CAT BOND TRIGGERS determine when investors lose principal. There are four main types:

1. INDEMNITY TRIGGERS:
Based on the actual losses of the sponsoring insurer.
- Most aligned with insurer's actual risk
- Investors bear risk that insurer may have unusual concentration of risk
- Slower settlement — must wait for actual loss development
- Most common for large, established sponsors with transparent books

2. INDUSTRY LOSS TRIGGERS (Index-based):
Based on total industry losses from an event, as measured by a third party (PCS for US, PERILS for Europe).
- Faster settlement
- Creates "basis risk" for sponsor: if industry loss is large but sponsor's portfolio had less exposure, sponsor may not recover even though cat bond triggers
- Example: Hurricane hits Florida hard, industry loss $60B, bond triggers. But insurer A had low Florida concentration — their loss was only $800M but they collected from the bond anyway (favorable). Insurer B had high Florida concentration — their loss was $3B but the industry index showed only $55B (just below trigger) — they collected nothing (unfavorable basis risk).

3. PARAMETRIC TRIGGERS:
Based on physical parameters of the event (earthquake magnitude and location, wind speed, storm surge height) rather than actual losses.
- Fastest settlement — measurement is objective
- Highest basis risk — a major earthquake could cause less loss than expected if it hits a low-density area
- Common for earthquake and pandemic bonds

4. MODELED LOSS TRIGGERS:
Based on running the event parameters through a catastrophe model (RMS, AIR, CoreLogic) to estimate what losses should be.
- Middle ground between parametric and indemnity
- Speed similar to parametric; basis risk lower than parametric

BASIS RISK — THE KEY RISK FOR POLICYHOLDERS:
When a catastrophe bond doesn't pay out despite a major disaster (because the trigger type created a mismatch), the insurer faces unexpected losses. This can:
- Impair insurer solvency
- Lead to claim delays or disputes
- Result in insurer insolvency and state guaranty fund involvement
Understanding that your insurer uses cat bonds, and what triggers they use, is relevant to understanding their financial stability.
"""
        },
        {
            "title": "The Insurance Market Cycle — Why Premiums Spike After Disasters",
            "text": """
THE INSURANCE MARKET CYCLE (also called the underwriting cycle) explains why premiums fluctuate dramatically over time.

THE HARD MARKET vs. SOFT MARKET:

SOFT MARKET (falling premiums, liberal underwriting):
- Occurs when insurers and reinsurers are well-capitalized
- Capital is abundant, competition drives prices down
- Underwriters accept more risk at lower premiums
- Coverage is easier to obtain
- Typical after several years without major losses

HARD MARKET (rising premiums, strict underwriting):
- Occurs after major loss events deplete capital
- Reinsurers tighten capacity and raise rates
- Primary insurers pass costs to consumers
- Coverage may become unavailable in highest-risk areas
- Typical after major hurricane seasons, wildfire years, or global accumulation events

HOW CAT BONDS AFFECT THE CYCLE:
When cat bonds perform (investors don't lose principal for several years), institutional capital floods into ILS funds, expanding capacity and moderating rates. When cat bonds trigger or near-trigger (2017, 2022), investors retreat, capacity contracts, and rates harden.

WHAT CAUSED THE 2022-2024 HARD MARKET:

1. Hurricane Ian (2022) — ~$60B insured loss, second-costliest US hurricane ever
2. Severe convective storms (2023) — record SCS losses exceeded $60B in a single year
3. California wildfire losses (2017-2023) — multiple $10B+ events
4. Global flood events — Germany (2021), Pakistan (2022)
5. Inflation — loss costs rose sharply as construction and labor costs spiked

Combined effect: Reinsurers withdrew capacity from US hurricane-exposed risks. Cat bond spreads widened from ~500bps to ~1000+bps. Florida primary market became severely stressed — multiple insolvencies, Citizens depopulation challenges, regulatory intervention.

WHAT THIS MEANS FOR YOUR PREMIUMS:
The hard/soft market cycle means that premium changes are NOT always about your individual risk changing. Your Florida homeowner premium may double in 2023-2024 not because your house became riskier but because:
1. Hurricane Ian depleted insurer capital
2. Reinsurance rates tripled
3. Your insurer passes through increased costs
4. State-regulated rate caps prevented adequate increases for years, creating pent-up adjustment

IMPLICATION: When the market hardens, shopping multiple carriers is essential. State residual markets (Citizens FL, TWIA TX) may become cost-competitive with private market during hard markets.
"""
        },
        {
            "title": "How Reinsurance Affects Your Insurance Coverage",
            "text": """
REINSURANCE is insurance for insurance companies. Your primary insurer (State Farm, Allstate, etc.) buys reinsurance to protect against catastrophic loss accumulation. Understanding reinsurance helps explain insurer behavior.

THE REINSURANCE STRUCTURE:

Quota share reinsurance:
Reinsurer takes a fixed percentage of all premiums and losses. Helps primary insurer manage capital requirements. Common in growing companies.

Excess of loss (XOL) reinsurance:
Primary insurer retains losses up to a retention level; reinsurer covers losses above that level up to a limit.
Example: $50M xs $50M means reinsurer pays losses between $50M and $100M.

Catastrophe XOL reinsurance:
Protects against accumulation of losses from a single catastrophe event.

REINSURANCE RENEWAL CYCLE:
Major reinsurance treaties renew on January 1 and June 1 (Florida-focused).
After a major loss year:
- Reinsurers raise rates at renewal
- Some withdraw capacity from certain risk areas
- Primary insurers must either absorb higher costs or pass to consumers
- Consumers see premium increases 6-18 months after the reinsurance market shifts

THE FLORIDA INSURER INSOLVENCY CRISIS (2022-2023):
Multiple Florida-focused homeowner insurers became insolvent:
- Lighthouse Property Insurance (2022)
- Avatar Property & Casualty (2022)
- FedNat (2022, partial)
- Weston Property & Casualty (2022)
- Others

Root causes:
1. Years of suppressed rates (regulatory caps prevented adequate premium increases)
2. Litigation abuse (assignment of benefits, attorney fee multipliers)
3. Hurricane Ian losses exceeded models
4. Reinsurance withdrawal

Consumer impact:
- Policyholders transferred to Citizens (last resort insurer)
- Claims payments delayed during insolvency proceedings
- State guaranty fund covers claims up to limits (typically $300K-$500K building coverage)

CHECKING YOUR INSURER'S FINANCIAL STRENGTH:
Before purchasing any property insurance:
1. Check AM Best rating (A- or better recommended; A++ is highest)
2. Check S&P, Moody's, or Fitch ratings if available
3. Check state department of insurance for complaints and regulatory actions
4. Verify insurer is admitted in your state (state guaranty fund protection)
5. Review insurer's reinsurance program quality in their annual report (for public companies)

Financial strength matters most when you need to file a claim — a financially weak insurer may delay payment, offer lowball settlements, or become insolvent exactly when you need them most.
"""
        },
    ]
}
]
from rr20 import get_rr20_corpus_additions
DOCUMENTS = DOCUMENTS + get_rr20_corpus_additions()