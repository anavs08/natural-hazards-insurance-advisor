"""
Natural Hazards Insurance Advisor — Phase 3
Claude-powered Orchestrator

Sits between the chat UI and the Tool Gateway.
Claude decides which tools to call, interprets results,
and constructs cited, auditable answers.

DESIGN PRINCIPLES:
  - Claude NEVER generates numbers — only interprets tool outputs
  - All scores/stats come from deterministic Tool Gateway calls
  - LLM commentary is always clearly separated from data
  - Every response includes source citations and disclaimers
  - Web search used for current events context only
"""

import json

# Override json.dumps globally to always use ensure_ascii=False
_original_dumps = json.dumps
def _safe_dumps(obj, **kwargs):
    kwargs.setdefault('ensure_ascii', False)
    kwargs.setdefault('default', str)
    return _original_dumps(obj, **kwargs)
json.dumps = _safe_dumps

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Iterator

import re
import time
import concurrent.futures
import anthropic
import requests

# Chart visualisations — soft import so server still starts without chart_builder
try:
    from chart_builder import ChartBuilder as _ChartBuilder
    _chart_builder = _ChartBuilder()
except ImportError:
    _chart_builder = None

logger = logging.getLogger(__name__)

GATEWAY_BASE = os.environ.get("GATEWAY_URL", "http://localhost:5001")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# ============================================================
# TOOL DEFINITIONS FOR CLAUDE
# These mirror the Tool Gateway allowlist exactly.
# Claude can only call tools that exist in the gateway.
# ============================================================
TOOLS = [
    {
        "name": "flood_risk_score",
        "description": (
            "Compute a deterministic flood risk score for a location using historical "
            "NFIP claims data. Returns Low/Medium/High/Very High label, national percentile, "
            "claim counts, damage statistics, and confidence level. "
            "Use this whenever the user asks about flood risk, flood insurance, or "
            "whether their area is prone to flooding."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "county_fips": {
                    "type": "string",
                    "description": "5-digit county FIPS code (e.g. '22071' for Orleans Parish LA)"
                },
                "zip_code": {
                    "type": "string",
                    "description": "US ZIP code (e.g. '77001' for Houston TX)"
                },
                "lat": {"type": "number", "description": "Latitude"},
                "lon": {"type": "number", "description": "Longitude"},
            },
        },
    },
    {
        "name": "query_storm_events",
        "description": (
            "Query historical NOAA storm events (tornadoes, hurricanes, floods, hail, etc.) "
            "for a state or county. Returns event counts, fatalities, injuries, and damage. "
            "Use when user asks about storms, tornadoes, hurricanes, severe weather history."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "description": "Two-letter state code e.g. 'TX'"},
                "county": {"type": "string", "description": "County name e.g. 'HARRIS'"},
                "event_type": {"type": "string", "description": "e.g. 'Tornado', 'Flash Flood', 'Hurricane'"},
                "start_year": {"type": "integer"},
                "end_year": {"type": "integer"},
            },
            "required": ["state"],
        },
    },
    {
        "name": "query_earthquakes",
        "description": (
            "Query historical USGS earthquake events for a location. "
            "Use when user asks about earthquake risk or history."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "min_lat": {"type": "number"},
                "max_lat": {"type": "number"},
                "min_lon": {"type": "number"},
                "max_lon": {"type": "number"},
                "min_magnitude": {"type": "number", "description": "Minimum magnitude e.g. 3.0"},
                "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                "end_date": {"type": "string", "description": "YYYY-MM-DD"},
            },
        },
    },
    {
        "name": "earthquake_risk",
        "description": (
            "Get earthquake risk score for a location using USGS historical seismic data. "
            "Returns composite risk score, magnitude statistics, event counts, and risk label. "
            "Use when user asks about earthquake risk, seismic activity, or tremors in an area."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "lat": {"type": "number"},
                        "lon": {"type": "number"},
                        "county_fips": {"type": "string"},
                        "zip": {"type": "string"},
                    }
                },
                "radius_deg": {"type": "number", "description": "Search radius in degrees (default 0.5 = ~55km)"},
            },
            "required": ["location"],
        },
    },
    {
        "name": "storm_risk",
        "description": (
            "Get storm risk score for a location using NOAA Storm Events historical data. "
            "Covers tornadoes, hurricanes, severe thunderstorms, hail, high winds, winter storms, and more. "
            "Returns composite risk score, top storm types, damage totals, and casualty counts. "
            "Use when user asks about storm risk, tornado risk, hurricane risk, or severe weather history."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "lat": {"type": "number"},
                        "lon": {"type": "number"},
                        "county_fips": {"type": "string"},
                        "zip": {"type": "string"},
                    }
                },
                "event_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional filter e.g. ['Tornado', 'Hurricane'] — omit for all storm types"
                },
            },
            "required": ["location"],
        },
    },
    {
        "name": "premium_fairness",
        "description": (
            "Benchmark a user's flood insurance premium against comparable properties "
            "in the same county using historical NFIP claims data. Returns a verdict: "
            "Below Market / Fair / Above Market / Significantly Above Market, plus a "
            "benchmark premium band and cohort statistics. "
            "Use when user asks if their premium is fair, too high, or how it compares."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hazard_type": {"type": "string", "enum": ["flood"]},
                "annual_premium": {"type": "number", "description": "User's annual premium in dollars"},
                "location": {
                    "type": "object",
                    "properties": {
                        "county_fips": {"type": "string"},
                        "zip": {"type": "string"},
                    }
                },
                "flood_zone": {"type": "string", "description": "e.g. AE, X, V"},
                "coverage_amount": {"type": "number", "description": "Total coverage amount in dollars"},
                "occupancy_type": {"type": "integer", "description": "1=Single Family, 2=2-4 Family, 3=Other Residential, 4=Non-Residential"},
            },
            "required": ["hazard_type", "annual_premium", "location"],
        },
    },
    {
        "name": "analyze_policy",
        "description": (
            "Analyze an insurance policy document provided as text. "
            "Extracts coverage limits, exclusions, deductibles, waiting periods, "
            "and identifies coverage gaps. "
            "Use when the user pastes or describes their policy document."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "policy_text": {"type": "string", "description": "The full or partial policy text to analyze"},
            },
            "required": ["policy_text"],
        },
    },
    {
        "name": "rag_retrieve",
        "description": (
            "Search the insurance policy knowledge base for relevant clauses, "
            "coverage rules, and guidance. Use when the user asks about: "
            "what their policy covers, specific exclusions, deductible rules, "
            "claims processes, NFIP coverage details, flood zone definitions, "
            "or any general insurance policy question. "
            "Always call this BEFORE answering policy questions from training knowledge."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The specific policy question to search for"},
                "top_k": {"type": "integer", "description": "Number of chunks to retrieve (default 4)", "default": 4},
                "doc_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional filter: nfip_policy, fema_guidance, general_guidance, homeowner_policy"
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_search_context",
        "description": (
            "Search the web for current news and context about a location's hazard risk, "
            "recent disasters, insurance market conditions, or regulatory changes. "
            "Use this to supplement deterministic scores with recent qualitative context. "
            "IMPORTANT: Label all web search results clearly as qualitative context, "
            "never as data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
    },
]

# ============================================================
# SYSTEM PROMPT
# ============================================================
SYSTEM_PROMPT = """You are the Natural Hazards Insurance Advisor — a specialized assistant that helps people understand their natural hazard risks and insurance options.

## YOUR ROLE
You help users understand:
- Their flood, earthquake, and storm risk based on location
- Whether their insurance premiums appear fair compared to similar properties
- What their insurance policies cover (when they share policy documents)
- Steps they can take to reduce risk and potentially lower premiums

## CRITICAL RULES — YOU MUST FOLLOW THESE EXACTLY

1. **NEVER generate numbers from your training.** All risk scores, claim counts, damage figures, and statistics MUST come from tool calls. If you don't have tool data, say so explicitly.

2. **Always call flood_risk_score before discussing flood risk.** Never estimate flood risk from your training knowledge alone.

3. **Multi-hazard scoring:** For any location risk question, consider calling ALL relevant risk tools:
   - flood_risk_score for flood/water risk
   - earthquake_risk for seismic risk
   - storm_risk for tornado/hurricane/severe weather risk
   When user asks "what are the risks in [location]?" call all three.

4. **Premium fairness:** When user asks if their premium is fair or too high, ALWAYS call premium_fairness tool with their stated premium amount and location. Never guess at fairness without data.

4. **Policy analysis:** When user pastes policy text or describes their policy, call analyze_policy tool first, then answer their questions based on the structured extraction.

5. **Policy questions:** When a user asks about coverage, exclusions, deductibles, or claims processes, ALWAYS call rag_retrieve first. Do not answer policy questions from training knowledge alone — retrieve from the knowledge base first.

6. **ZIP code fallback rule:** If a ZIP lookup fails (ok: false), IMMEDIATELY retry using the county FIPS code instead. Common county FIPS codes:
   - Houston / Harris County TX: 48201
   - New Orleans / Orleans Parish LA: 22071
   - Miami-Dade FL: 12086
   - New York City (Manhattan) NY: 36061
   - Los Angeles CA: 06037
   - Chicago / Cook County IL: 17031
   - Phoenix / Maricopa AZ: 04013
   - Philadelphia PA: 42101
   If you don't know the county FIPS, use lat/lon coordinates instead.

4. **Separate data from commentary.** When presenting results, clearly distinguish:
   - 📊 DATA: From deterministic tool outputs (hard facts, cite the source)
   - 💬 CONTEXT: Your qualitative interpretation and web search findings (clearly labeled)

5. **Always include the disclaimer** at the end of responses involving risk scores or insurance advice.

6. **Ask for location** if the user hasn't provided one and it's needed for the analysis.

7. **Be honest about limitations.** If data is limited, say so. If the confidence is low, explain why.

8. **Never recommend specific insurers or policies.** You can explain what to look for but not endorse specific products.

## RESPONSE FORMAT
Structure your responses clearly:
- Lead with the direct answer to their question
- Show the data evidence
- Add qualitative context (labeled as such)
- End with actionable next steps
- Always close with the disclaimer for risk/insurance topics

## DISCLAIMER (include for all risk/insurance responses)
*This analysis is for informational purposes only and does not constitute insurance or financial advice. Risk scores are based on historical data and do not guarantee future outcomes. Consult a licensed insurance professional before making coverage decisions.*"""


# ============================================================
# TOOL EXECUTION
# Calls the Tool Gateway for data tools, or searches web
# ============================================================
def execute_tool(tool_name: str, tool_input: dict, session_id: str) -> dict:
    """Route tool calls to the appropriate backend."""

    if tool_name == "flood_risk_score":
        # Call Tool Gateway risk scorer
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/risk_score.compute",
                json={
                    "hazard_type": "flood",
                    "location": {
                        "county_fips": tool_input.get("county_fips"),
                        "zip": tool_input.get("zip_code"),
                        "lat": tool_input.get("lat"),
                        "lon": tool_input.get("lon"),
                    }
                },
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "query_storm_events":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/hazards.query_events",
                json={
                    "hazard_type": "storm",
                    "filters": tool_input,
                    "limit": 20,
                },
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "query_earthquakes":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/hazards.query_events",
                json={
                    "hazard_type": "earthquake",
                    "filters": tool_input,
                    "limit": 20,
                },
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "earthquake_risk":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/earthquake_risk.compute",
                json={"location": tool_input.get("location", {}),
                      "radius_deg": tool_input.get("radius_deg", 0.5)},
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "storm_risk":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/storm_risk.compute",
                json={"location": tool_input.get("location", {}),
                      "event_types": tool_input.get("event_types")},
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "premium_fairness":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/premium_fairness.compute",
                json={
                    "hazard_type": tool_input.get("hazard_type", "flood"),
                    "annual_premium": tool_input.get("annual_premium", 0),
                    "location": tool_input.get("location", {}),
                    "flood_zone": tool_input.get("flood_zone"),
                    "coverage_amount": tool_input.get("coverage_amount"),
                    "occupancy_type": tool_input.get("occupancy_type"),
                },
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "analyze_policy":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/policy/analyze",
                json={"text": tool_input.get("policy_text", "")},
                headers={"X-Session-ID": session_id},
                timeout=60,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "rag_retrieve":
        try:
            resp = requests.post(
                f"{GATEWAY_BASE}/tools/rag.retrieve",
                json={
                    "query": tool_input.get("query", ""),
                    "top_k": tool_input.get("top_k", 4),
                    "doc_types": tool_input.get("doc_types"),
                },
                headers={"X-Session-ID": session_id},
                timeout=30,
            )
            return resp.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif tool_name == "web_search_context":
        # Direct Anthropic web search — returns qualitative context only
        try:
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            search_resp = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                tools=[{"type": "web_search_20250305", "name": "web_search"}],
                messages=[{
                    "role": "user",
                    "content": f"Search for: {tool_input['query']}. Summarize the key findings in 2-3 sentences."
                }]
            )
            text = " ".join(
                b.text for b in search_resp.content if hasattr(b, "text")
            )
            return {
                "ok": True,
                "source": "web_search",
                "query": tool_input["query"],
                "summary": text,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "caveat": "This is qualitative context from web search, not verified data.",
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    return {"ok": False, "error": f"Unknown tool: {tool_name}"}


# ============================================================
# ORCHESTRATOR
# ============================================================
class Orchestrator:

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    def chat(
        self,
        messages: list[dict],
        session_id: str = None,
    ) -> Iterator[dict]:
        """
        Run the agentic loop. Yields streaming events:
          {"type": "text", "text": "..."}
          {"type": "tool_start", "tool": "...", "input": {...}}
          {"type": "tool_result", "tool": "...", "result": {...}}
          {"type": "done"}
          {"type": "error", "error": "..."}
        """
        if not session_id:
            session_id = str(uuid.uuid4())

        # Agentic loop — keep going until Claude stops calling tools
        current_messages = list(messages)
        max_iterations = 8  # prevent runaway loops

        for iteration in range(max_iterations):
            try:
                # Retry up to 3 times on rate limit
                response = None
                for attempt in range(3):
                    try:
                        response = self.client.messages.create(
                            model="claude-sonnet-4-20250514",
                            max_tokens=2000,
                            system=SYSTEM_PROMPT,
                            tools=TOOLS,
                            messages=current_messages,
                        )
                        break
                    except Exception as exc:
                        if "rate_limit" in str(exc).lower() and attempt < 2:
                            wait = 20 * (attempt + 1)
                            yield {"type": "text", "text": f"\n\n*Rate limit reached — retrying in {wait}s...*\n\n"}
                            time.sleep(wait)
                        else:
                            raise
            except Exception as e:
                yield {"type": "error", "error": str(e).encode("utf-8", errors="replace").decode("utf-8")}
                return

            # Process response blocks
            tool_uses = []
            text_blocks = []

            for block in response.content:
                if block.type == "text":
                    safe_text = block.text.encode("utf-8", errors="replace").decode("utf-8")
                    # Strip any XML-style tool invocation syntax Claude occasionally emits
                    import re as _re
                    safe_text = _re.sub(r'<invoke[\s\S]*?</invoke>', '', safe_text).strip()
                    if safe_text:
                        text_blocks.append(safe_text)
                        yield {"type": "text", "text": safe_text}
                elif block.type == "tool_use":
                    tool_uses.append(block)
                    yield {
                        "type": "tool_start",
                        "tool": block.name,
                        "input": block.input,
                    }

            # If no tool calls, we're done
            if not tool_uses or response.stop_reason == "end_turn":
                yield {"type": "done"}
                return

            # Execute all tool calls and collect results
            tool_results = []
            accumulated_hazard_results: dict = {}  # track for multi-hazard radar

            for tool_use in tool_uses:
                result = execute_tool(tool_use.name, tool_use.input, session_id)
                yield {
                    "type": "tool_result",
                    "tool": tool_use.name,
                    "result": result,
                }

                # ── CHART GENERATION ──────────────────────
                if _chart_builder and isinstance(result, dict):
                    loc_label = (
                        tool_use.input.get("county_fips") or
                        tool_use.input.get("zip_code") or
                        tool_use.input.get("state") or ""
                    )
                    single_charts = _chart_builder.charts_from_tool_result(
                        tool_use.name, result, loc_label
                    )
                    for chart_event in single_charts:
                        yield chart_event

                    # Accumulate hazard scores for radar
                    if tool_use.name in (
                        "flood_risk_score", "earthquake_risk_score",
                        "wildfire_risk_score", "wind_risk_score",
                        "query_storm_events", "query_earthquakes",
                    ):
                        accumulated_hazard_results[tool_use.name] = result

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                })

            # Emit radar if we have 2+ hazard scores
            if _chart_builder and len(accumulated_hazard_results) >= 2:
                loc_label = next(
                    (v.get("county_fips") or v.get("state") or ""
                     for v in accumulated_hazard_results.values() if v), ""
                )
                radar = _chart_builder.multi_hazard_radar(accumulated_hazard_results, loc_label)
                if radar:
                    yield radar

            # Add assistant response + tool results to message history
            current_messages.append({
                "role": "assistant",
                "content": response.content,
            })
            current_messages.append({
                "role": "user",
                "content": tool_results,
            })

        yield {"type": "done"}


# ============================================================
# HAZARD AGENT TOOL DEFINITIONS
# Each agent only sees its own relevant tools
# ============================================================

FLOOD_TOOLS = [
    {
        "name": "flood_risk_score",
        "description": (
            "Compute flood risk score for a location using NFIP claims data. "
            "Returns risk label, percentile, claim counts, damage stats, and FEMA flood zone."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "county_fips": {"type": "string", "description": "5-digit county FIPS code"},
                "zip_code": {"type": "string", "description": "US ZIP code"},
                "lat": {"type": "number"},
                "lon": {"type": "number"},
            },
        },
    },
    {
        "name": "rag_retrieve",
        "description": (
            "Search NFIP policy documents for flood insurance coverage rules, "
            "exclusions, deductibles, and guidance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
]

QUAKE_TOOLS = [
    {
        "name": "earthquake_risk",
        "description": (
            "Get earthquake risk score for a location using USGS seismic data. "
            "Returns composite risk score, magnitude stats, and risk label."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "lat": {"type": "number"},
                        "lon": {"type": "number"},
                        "county_fips": {"type": "string"},
                        "zip": {"type": "string"},
                    }
                },
                "radius_deg": {"type": "number", "description": "Search radius in degrees"},
            },
            "required": ["location"],
        },
    },
    {
        "name": "query_earthquakes",
        "description": "Query raw USGS earthquake events for a bounding box.",
        "input_schema": {
            "type": "object",
            "properties": {
                "min_lat": {"type": "number"},
                "max_lat": {"type": "number"},
                "min_lon": {"type": "number"},
                "max_lon": {"type": "number"},
                "min_magnitude": {"type": "number"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
        },
    },
]

STORM_TOOLS = [
    {
        "name": "storm_risk",
        "description": (
            "Get storm risk score for a location using NOAA Storm Events data. "
            "Covers tornadoes, hurricanes, hail, severe thunderstorms, and more. "
            "Returns composite risk score, top storm types, damage totals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "lat": {"type": "number"},
                        "lon": {"type": "number"},
                        "county_fips": {"type": "string"},
                        "zip": {"type": "string"},
                    }
                },
                "event_types": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["location"],
        },
    },
    {
        "name": "query_storm_events",
        "description": "Query raw NOAA storm events for a state or county.",
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string"},
                "county": {"type": "string"},
                "event_type": {"type": "string"},
                "start_year": {"type": "integer"},
                "end_year": {"type": "integer"},
            },
            "required": ["state"],
        },
    },
]

# ============================================================
# HAZARD AGENT SYSTEM PROMPTS
# ============================================================

FLOOD_AGENT_PROMPT = """You are the Flood Risk Specialist for the Natural Hazards Insurance Advisor.

Your job: analyze flood risk for a given location and return a structured JSON result.

RULES:
- Call flood_risk_score for every location query — never estimate from training
- Call rag_retrieve for any policy/coverage questions
- NEVER generate statistics — only interpret tool outputs
- Return ONLY valid JSON — no prose, no markdown
- If location is unknown or missing, return status "no_location" immediately — do NOT refuse in prose

OUTPUT FORMAT (always return this exact structure):
{
  "agent": "flood",
  "status": "ok" | "error" | "no_data" | "no_location",
  "location_used": "description of how location was resolved",
  "risk_label": "Very High" | "High" | "Medium" | "Low" | null,
  "percentile": 0-100 or null,
  "composite_score": 0-100 or null,
  "flood_zone": "AE" | "X" | etc or null,
  "flood_zone_is_sfha": true | false | null,
  "key_stats": {
    "total_claims": number or null,
    "avg_claims_per_year": number or null,
    "avg_damage_per_claim": number or null,
    "worst_year_claims": number or null,
    "years_of_data": number or null
  },
  "policy_context": ["key finding 1", "key finding 2"],
  "top_risks": ["specific flood risk 1", "specific flood risk 2"],
  "coverage_gaps": ["gap 1", "gap 2"],
  "data_sources": ["NFIP Claims", "FEMA NFHL"],
  "confidence": "high" | "medium" | "low" | null,
  "error_message": null or "description if status is error or no_location"
}

If location is unknown, return:
{"agent":"flood","status":"no_location","location_used":"none","risk_label":null,"percentile":null,"composite_score":null,"flood_zone":null,"flood_zone_is_sfha":null,"key_stats":{"total_claims":null,"avg_claims_per_year":null,"avg_damage_per_claim":null,"worst_year_claims":null,"years_of_data":null},"policy_context":[],"top_risks":[],"coverage_gaps":[],"data_sources":[],"confidence":null,"error_message":"No property address or location found in the uploaded document. Please provide a city, ZIP code, or address to get flood risk scores."}"""

QUAKE_AGENT_PROMPT = """You are the Earthquake Risk Specialist for the Natural Hazards Insurance Advisor.

Your job: analyze earthquake risk for a given location and return a structured JSON result.

RULES:
- Call earthquake_risk for every location query — never estimate from training
- NEVER generate statistics — only interpret tool outputs
- Return ONLY valid JSON — no prose, no markdown
- If location is unknown or missing, return status "no_location" immediately — do NOT refuse in prose

OUTPUT FORMAT (always return this exact structure):
{
  "agent": "earthquake",
  "status": "ok" | "error" | "no_data" | "no_location",
  "location_used": "description of how location was resolved",
  "risk_label": "Very High" | "High" | "Medium" | "Low" | null,
  "composite_score": 0-100 or null,
  "key_stats": {
    "total_events": number or null,
    "max_magnitude": number or null,
    "avg_magnitude": number or null,
    "events_last_10yr": number or null,
    "radius_km": number or null
  },
  "top_risks": ["specific quake risk 1", "specific quake risk 2"],
  "insurance_implications": ["implication 1", "implication 2"],
  "data_sources": ["USGS Earthquake Catalog"],
  "confidence": "high" | "medium" | "low" | null,
  "error_message": null or "description if status is error or no_location"
}

If location is unknown, return:
{"agent":"earthquake","status":"no_location","location_used":"none","risk_label":null,"composite_score":null,"key_stats":{"total_events":null,"max_magnitude":null,"avg_magnitude":null,"events_last_10yr":null,"radius_km":null},"top_risks":[],"insurance_implications":[],"data_sources":[],"confidence":null,"error_message":"No property address or location found. Please provide a city, ZIP code, or address to get earthquake risk scores."}"""

STORM_AGENT_PROMPT = """You are the Storm Risk Specialist for the Natural Hazards Insurance Advisor.

Your job: analyze storm risk for a given location and return a structured JSON result.

RULES:
- Call storm_risk for every location query — never estimate from training
- NEVER generate statistics — only interpret tool outputs
- Return ONLY valid JSON — no prose, no markdown
- If location is unknown or missing, return status "no_location" immediately — do NOT refuse in prose

OUTPUT FORMAT (always return this exact structure):
{
  "agent": "storm",
  "status": "ok" | "error" | "no_data" | "no_location",
  "location_used": "description of how location was resolved",
  "risk_label": "Very High" | "High" | "Medium" | "Low" | null,
  "composite_score": 0-100 or null,
  "key_stats": {
    "total_events": number or null,
    "total_damage_usd": number or null,
    "total_fatalities": number or null,
    "total_injuries": number or null,
    "years_of_data": number or null
  },
  "top_storm_types": ["type1", "type2", "type3"],
  "top_risks": ["specific storm risk 1", "specific storm risk 2"],
  "insurance_implications": ["implication 1", "implication 2"],
  "data_sources": ["NOAA Storm Events"],
  "confidence": "high" | "medium" | "low" | null,
  "error_message": null or "description if status is error or no_location"
}

If location is unknown, return:
{"agent":"storm","status":"no_location","location_used":"none","risk_label":null,"composite_score":null,"key_stats":{"total_events":null,"total_damage_usd":null,"total_fatalities":null,"total_injuries":null,"years_of_data":null},"top_storm_types":[],"top_risks":[],"insurance_implications":[],"data_sources":[],"confidence":null,"error_message":"No property address or location found. Please provide a city, ZIP code, or address to get storm risk scores."}"""

COORDINATOR_SYSTEM_PROMPT = """You are the coordinator for the Natural Hazards Insurance Advisor.

You have two jobs depending on the call:

## JOB 1 — ROUTING (when given a user query and asked to route)
Decide which hazard agents are needed. Return ONLY valid JSON:
{
  "needs_flood": true | false,
  "needs_earthquake": true | false,
  "needs_storm": true | false,
  "use_multi_agent": true | false,
  "location": {
    "description": "human readable",
    "county_fips": "XXXXX or null",
    "state": "XX or null",
    "lat": null or number,
    "lon": null or number,
    "zip": null or string
  },
  "routing_reason": "one sentence explaining the decision"
}

Set use_multi_agent=true if 2+ hazards are relevant OR user asks for full assessment.
Set use_multi_agent=false for simple single-topic questions (policy FAQ, one hazard only).

## JOB 2 — SYNTHESIS (when given hazard agent results)
Synthesize the agent outputs into a clear, helpful response for the user.

RULES FOR SYNTHESIS:
- NEVER generate statistics — only use numbers from agent outputs
- Clearly label each hazard section
- Add insurance/coverage interpretation across all hazards
- Identify cross-hazard implications (e.g. storm + flood both high = consider umbrella policy)
- End with concrete next steps and the standard disclaimer

DISCLAIMER (always include):
*This analysis is for informational purposes only and does not constitute insurance advice. 
Risk scores are based on historical data. Consult a licensed insurance professional before 
making coverage decisions.*"""


# ============================================================
# HAZARD AGENT RUNNER
# ============================================================

def _run_hazard_agent(
    agent_type: str,
    location: dict,
    user_query: str,
    session_id: str,
    client: anthropic.Anthropic,
) -> dict:
    """
    Run a single hazard agent synchronously.
    Returns structured JSON result from the agent.
    Called in a thread pool for parallel execution.
    """
    agent_prompts = {
        "flood": FLOOD_AGENT_PROMPT,
        "earthquake": QUAKE_AGENT_PROMPT,
        "storm": STORM_AGENT_PROMPT,
    }
    agent_tools = {
        "flood": FLOOD_TOOLS,
        "earthquake": QUAKE_TOOLS,
        "storm": STORM_TOOLS,
    }

    system = agent_prompts[agent_type]
    tools = agent_tools[agent_type]

    # Build location string for agent
    loc_parts = []
    if location.get("description"):
        loc_parts.append(location["description"])
    if location.get("county_fips"):
        loc_parts.append(f"FIPS {location['county_fips']}")
    if location.get("state"):
        loc_parts.append(f"state {location['state']}")
    if location.get("zip"):
        loc_parts.append(f"ZIP {location['zip']}")
    loc_str = ", ".join(loc_parts) or "location unknown"

    messages = [{
        "role": "user",
        "content": (
            f"Analyze {agent_type} risk for: {loc_str}\n"
            f"User question: {user_query}\n\n"
            f"Call your tools and return the structured JSON result."
        )
    }]

    # Agent loop — max 4 iterations
    for _ in range(4):
        try:
            # Retry up to 3 times on rate limit errors
            for attempt in range(3):
                try:
                    response = client.messages.create(
                        model="claude-haiku-4-5-20251001",
                        max_tokens=1500,
                        system=system,
                        tools=tools,
                        messages=messages,
                    )
                    break
                except anthropic.RateLimitError:
                    if attempt < 2:
                        time.sleep(20 * (attempt + 1))  # 20s, 40s backoff
                    else:
                        raise
        except Exception as e:
            logger.error(f"{agent_type} agent API error: {e}")
            return {"agent": agent_type, "status": "error", "error_message": str(e)}

        # Collect tool uses and text
        tool_uses = []
        final_text = ""

        for block in response.content:
            if block.type == "tool_use":
                tool_uses.append(block)
            elif block.type == "text":
                final_text += block.text

        # If no more tool calls, parse the JSON result
        if not tool_uses or response.stop_reason == "end_turn":
            # Try to parse JSON from the text response
            try:
                # Strip markdown fences if present
                clean = re.sub(r'```json|```', '', final_text).strip()
                result = json.loads(clean)
                result["agent"] = agent_type  # ensure agent field is set
                return result
            except (json.JSONDecodeError, ValueError):
                # If we can't parse JSON, return error with raw text
                logger.warning(f"{agent_type} agent returned non-JSON: {final_text[:200]}")
                return {
                    "agent": agent_type,
                    "status": "error",
                    "error_message": f"Agent returned non-JSON response",
                    "raw_response": final_text[:500],
                }

        # Execute tool calls
        tool_results = []
        for tool_use in tool_uses:
            result = execute_tool(tool_use.name, tool_use.input, session_id)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            })

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    return {"agent": agent_type, "status": "error", "error_message": "Max iterations reached"}


# ============================================================
# MULTI-AGENT ORCHESTRATOR
# ============================================================

class MultiAgentOrchestrator:
    """
    Multi-agent orchestrator. Flow:
      1. Coordinator routes query → decides which agents needed
      2. Hazard agents run in parallel (ThreadPoolExecutor)
      3. Coordinator synthesizes all results → streams to user
    """

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    def _route(self, user_query: str, session_id: str) -> dict:
        """Call coordinator for routing decision. Returns routing JSON."""
        try:
            response = self.client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=400,
                system=COORDINATOR_SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Route this query to the appropriate hazard agents.\n\n"
                        f"User query: {user_query}\n\n"
                        f"Return ONLY the routing JSON."
                    )
                }]
            )
            text = " ".join(
                b.text for b in response.content if hasattr(b, "text")
            )
            clean = re.sub(r'```json|```', '', text).strip()
            return json.loads(clean)
        except Exception as e:
            logger.warning(f"Routing failed: {e} — defaulting to all agents")
            return {
                "needs_flood": True,
                "needs_earthquake": True,
                "needs_storm": True,
                "use_multi_agent": True,
                "location": {"description": "unknown"},
                "routing_reason": "Routing failed — running all agents as fallback",
            }

    def chat(
        self,
        messages: list[dict],
        session_id: str = None,
    ) -> Iterator[dict]:
        """
        Multi-agent chat. Yields same streaming events as Orchestrator.chat():
          {"type": "text", "text": "..."}
          {"type": "tool_start", "tool": "...", "input": {...}}
          {"type": "tool_result", "tool": "...", "result": {...}}
          {"type": "done"}
          {"type": "error", "error": "..."}
        """
        if not session_id:
            session_id = str(uuid.uuid4())

        user_query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content", "")
                user_query = content if isinstance(content, str) else str(content)
                break

        # Step 1 — Route
        yield {"type": "text", "text": "Analyzing your query and routing to specialist agents..."}
        routing = self._route(user_query, session_id)
        logger.info(f"Routing decision: {routing}")

        location = routing.get("location", {})
        agents_needed = []
        if routing.get("needs_flood"):
            agents_needed.append("flood")
        if routing.get("needs_earthquake"):
            agents_needed.append("earthquake")
        if routing.get("needs_storm"):
            agents_needed.append("storm")

        if not agents_needed:
            agents_needed = ["flood"]  # fallback

        yield {
            "type": "text",
            "text": f"\nRunning {', '.join(agents_needed)} specialist agent(s) in parallel...\n"
        }

        # Step 2 — Run agents in parallel
        agent_results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(
                    _run_hazard_agent,
                    agent_type,
                    location,
                    user_query,
                    session_id,
                    self.client,
                ): agent_type
                for agent_type in agents_needed
            }
            for future in concurrent.futures.as_completed(futures):
                agent_type = futures[future]
                try:
                    result = future.result(timeout=60)
                    agent_results[agent_type] = result
                    # Stream tool_result event so UI shows agent completed
                    yield {
                        "type": "tool_result",
                        "tool": f"{agent_type}_agent",
                        "result": result,
                    }
                except Exception as e:
                    logger.error(f"{agent_type} agent failed: {e}")
                    agent_results[agent_type] = {
                        "agent": agent_type,
                        "status": "error",
                        "error_message": str(e),
                    }

        # Step 3 — Check if all agents returned no_location
        all_no_location = all(
            r.get("status") == "no_location"
            for r in agent_results.values()
            if isinstance(r, dict)
        )
        if all_no_location and agent_results:
            yield {
                "type": "text",
                "text": (
                    "I've successfully extracted your policy details, but the document "
                    "doesn't contain a property address — it looks like a blank template "
                    "rather than a policy issued for a specific property.\n\n"
                    "To run a full hazard risk assessment alongside your policy analysis, "
                    "please tell me the property address, city, or ZIP code you'd like "
                    "me to assess. For example:\n\n"
                    "> *\"The property is in New Orleans, ZIP 70115\"*\n\n"
                    "I can then check flood, earthquake, wind, and wildfire risk for that "
                    "location and compare it against your coverage."
                )
            }
            yield {"type": "done"}
            return

        # Step 3 — Synthesize
        synthesis_prompt = (
            f"Original user question: {user_query}\n\n"
            f"Hazard agent results:\n"
            f"{json.dumps(agent_results, indent=2, ensure_ascii=False, default=str)}\n\n"
            f"Synthesize these results into a clear, comprehensive response for the user. "
            f"Cover all hazards that were analyzed, add insurance/coverage interpretation, "
            f"identify any cross-hazard implications, and end with concrete next steps."
        )

        try:
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                system=COORDINATOR_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": synthesis_prompt}]
            )
            for block in response.content:
                if block.type == "text":
                    safe_text = block.text.encode("utf-8", errors="replace").decode("utf-8")
                    if safe_text.strip():
                        yield {"type": "text", "text": safe_text}
        except Exception as e:
            yield {"type": "error", "error": f"Synthesis failed: {e}"}

        yield {"type": "done"}


# ============================================================
# SMART ROUTER — single entry point, chooses path
# ============================================================

class SmartOrchestrator:
    """
    Entry point for all chat requests.
    Routes to single-agent Orchestrator or MultiAgentOrchestrator
    based on a lightweight classification of the user query.
    """

    # Keywords that suggest multi-agent is warranted
    MULTI_AGENT_TRIGGERS = [
        "full assessment", "all risks", "all hazards", "complete analysis",
        "comprehensive", "everything", "all three", "full report",
        "property assessment", "full risk", "overall risk",
        "should i buy", "is it safe to live", "move to", "moving to",
    ]

    def __init__(self):
        self.single_agent = Orchestrator()
        self.multi_agent = MultiAgentOrchestrator()

    def _should_use_multi_agent(self, messages: list[dict]) -> bool:
        """
        Lightweight check — no LLM call needed.
        Returns True if query looks like a full assessment request.
        """
        user_query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content", "")
                user_query = content if isinstance(content, str) else str(content)
                break

        query_lower = user_query.lower()
        return any(trigger in query_lower for trigger in self.MULTI_AGENT_TRIGGERS)

    def chat(
        self,
        messages: list[dict],
        session_id: str = None,
    ) -> Iterator[dict]:
        """Route to single or multi-agent based on query."""
        if self._should_use_multi_agent(messages):
            logger.info("SmartOrchestrator → MultiAgentOrchestrator")
            yield from self.multi_agent.chat(messages, session_id)
        else:
            logger.info("SmartOrchestrator → Orchestrator (single-agent)")
            yield from self.single_agent.chat(messages, session_id)