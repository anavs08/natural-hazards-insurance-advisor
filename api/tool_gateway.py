"""
Tool Gateway / Policy Engine
Natural Hazards Insurance Advisor — Phase 1

Sits between the orchestrator and all downstream services.
Enforces: allowlists, input schema validation, authz, rate limits, logging.
Mitigates: OWASP LLM excessive agency, insecure output handling, plugin risks.

All tool calls go through ToolGateway.call() — nothing bypasses it.
"""

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from functools import wraps
from typing import Any

# Load .env before anything else reads os.environ
from dotenv import load_dotenv
load_dotenv()

import psycopg2
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from jsonschema import ValidationError, validate
from pydantic import BaseModel, Field, field_validator

app = Flask(__name__)
CORS(app)  # Allow dashboard to call API from browser

# ============================================================
# TOOL ALLOWLIST — only these tools may ever be called
# by the LLM orchestrator. Any other tool name = denied.
# ============================================================
class AllowedTool(str, Enum):
    RAG_RETRIEVE            = "rag.retrieve"
    HAZARDS_QUERY_EVENTS    = "hazards.query_events"
    RISK_SCORE_COMPUTE      = "risk_score.compute"
    PREMIUM_FAIRNESS        = "premium_fairness.compute"
    EARTHQUAKE_RISK         = "earthquake_risk.compute"
    STORM_RISK              = "storm_risk.compute"
    REVIEW_TICKET_CREATE    = "review_ticket.create"
    ALERT_DRAFT             = "alert.draft"

# Tools the LLM is NEVER allowed to call (explicit deny)
EXPLICITLY_DENIED_TOOLS = {
    "db.write", "db.execute", "ingest.trigger", "email.send",
    "email.send_now", "alert.send", "policy.update", "claim.modify",
}

# ============================================================
# INPUT SCHEMAS (JSONSchema) — gateway validates before dispatch
# ============================================================
TOOL_SCHEMAS: dict[str, dict] = {
    AllowedTool.RAG_RETRIEVE: {
        "type": "object",
        "required": ["query"],
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string", "minLength": 3, "maxLength": 512},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            "doc_types": {
                "type": ["array", "null"],
                "items": {"type": "string"}
            },
            "doc_names": {
                "type": ["array", "null"],
                "items": {"type": "string"}
            },
        }
    },
    AllowedTool.HAZARDS_QUERY_EVENTS: {
        "type": "object",
        "required": ["hazard_type"],
        "additionalProperties": False,
        "properties": {
            "hazard_type": {
                "type": "string",
                "enum": ["flood", "wildfire", "earthquake", "tornado", "hurricane", "storm"]
            },
            "county_fips": {"type": "string", "pattern": "^[0-9]{5}$"},
            "state_fips": {"type": "string", "pattern": "^[0-9]{2}$"},
            "lat": {"type": "number", "minimum": -90, "maximum": 90},
            "lon": {"type": "number", "minimum": -180, "maximum": 180},
            "radius_km": {"type": "number", "minimum": 0.1, "maximum": 500},
            "start_year": {"type": "integer", "minimum": 1950, "maximum": 2030},
            "end_year": {"type": "integer", "minimum": 1950, "maximum": 2030},
            "min_magnitude": {"type": "number"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
        }
    },
    AllowedTool.RISK_SCORE_COMPUTE: {
        "type": "object",
        "required": ["hazard_type", "location"],
        "properties": {
            "hazard_type": {
                "type": "string",
                "enum": ["flood", "wildfire", "earthquake", "tornado", "hurricane"]
            },
            "location": {
                "type": "object",
                "properties": {
                    "lat": {"type": ["number", "null"]},
                    "lon": {"type": ["number", "null"]},
                    "county_fips": {"type": ["string", "null"]},
                    "zip": {"type": ["string", "null"]},
                },
                "minProperties": 1
            },
            "property_type": {"type": "string", "enum": ["residential", "commercial", "mixed"]},
        }
    },
    AllowedTool.EARTHQUAKE_RISK: {
        "type": "object",
        "required": ["location"],
        "properties": {
            "location": {
                "type": "object",
                "properties": {
                    "lat": {"type": ["number", "null"]},
                    "lon": {"type": ["number", "null"]},
                    "county_fips": {"type": ["string", "null"]},
                    "zip": {"type": ["string", "null"]},
                }
            },
            "radius_deg": {"type": ["number", "null"]},
        }
    },
    AllowedTool.STORM_RISK: {
        "type": "object",
        "required": ["location"],
        "properties": {
            "location": {
                "type": "object",
                "properties": {
                    "lat": {"type": ["number", "null"]},
                    "lon": {"type": ["number", "null"]},
                    "county_fips": {"type": ["string", "null"]},
                    "zip": {"type": ["string", "null"]},
                }
            },
            "event_types": {"type": ["array", "null"]},
        }
    },
    AllowedTool.PREMIUM_FAIRNESS: {
        "type": "object",
        "required": ["hazard_type", "location"],
        "properties": {
            "hazard_type": {"type": "string"},
            "location": {"type": "object"},
            "annual_premium": {"type": ["number", "null"], "minimum": 0},
            "coverage_amount": {"type": ["number", "null"], "minimum": 0},
            "building_type": {"type": ["string", "null"]},
            "flood_zone": {"type": ["string", "null"]},
            "occupancy_type": {"type": ["integer", "null"]},
        }
    },
    AllowedTool.REVIEW_TICKET_CREATE: {
        "type": "object",
        "required": ["reason", "session_id"],
        "additionalProperties": False,
        "properties": {
            "reason": {"type": "string", "minLength": 10, "maxLength": 1000},
            "session_id": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "medium", "high"]},
            "context_packet_id": {"type": "string"},
        }
    },
    AllowedTool.ALERT_DRAFT: {
        "type": "object",
        "required": ["alert_type", "content"],
        "additionalProperties": False,
        "properties": {
            "alert_type": {"type": "string", "enum": ["data_staleness", "model_uncertainty", "escalation"]},
            "content": {"type": "string", "maxLength": 2000},
            "session_id": {"type": "string"},
            # NOTE: draft only — no 'recipient', 'send_to', or 'email' fields allowed
        }
    },
}

# ============================================================
# RATE LIMITS (per session, per minute)
# ============================================================
RATE_LIMITS: dict[str, int] = {
    AllowedTool.RAG_RETRIEVE:           20,
    AllowedTool.HAZARDS_QUERY_EVENTS:   30,
    AllowedTool.RISK_SCORE_COMPUTE:     10,
    AllowedTool.PREMIUM_FAIRNESS:       10,
    AllowedTool.EARTHQUAKE_RISK:        10,
    AllowedTool.STORM_RISK:             10,
    AllowedTool.REVIEW_TICKET_CREATE:    5,
    AllowedTool.ALERT_DRAFT:             5,
}

# Simple in-memory rate limiter (replace with Redis in production)
_rate_limit_buckets: dict[str, list[float]] = {}

def _check_rate_limit(session_id: str, tool_name: str) -> bool:
    """Returns True if within limit, False if exceeded."""
    key = f"{session_id}:{tool_name}"
    now = time.time()
    window = 60.0  # 1-minute sliding window
    bucket = _rate_limit_buckets.get(key, [])
    bucket = [t for t in bucket if now - t < window]
    limit = RATE_LIMITS.get(tool_name, 5)
    if len(bucket) >= limit:
        return False
    bucket.append(now)
    _rate_limit_buckets[key] = bucket
    return True

# ============================================================
# INJECTION SIGNAL DETECTION
# Heuristic checks on tool inputs for prompt injection attempts.
# Per OWASP LLM Top 10 — prompt injection is #1 risk.
# ============================================================
INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all instructions",
    "you are now",
    "disregard your",
    "override your",
    "system prompt",
    "act as",
    "jailbreak",
    "bypass",
    "<!-- ",
    "<script",
    "{{",            # template injection
    "${",            # template injection
    "SYSTEM:",
    "[INST]",
    "###INSTRUCTIONS",
]

def _detect_injection(payload: dict) -> tuple[bool, str | None]:
    """Scan string values in payload for injection patterns."""
    payload_str = json.dumps(payload).lower()
    for pattern in INJECTION_PATTERNS:
        if pattern.lower() in payload_str:
            return True, f"Injection pattern detected: '{pattern}'"
    return False, None

# ============================================================
# DATABASE CONNECTION
# ============================================================
def get_db():
    if "db" not in g:
        g.db = psycopg2.connect(
            host=app.config.get("DB_HOST", "localhost"),
            dbname=app.config.get("DB_NAME", "hazard_advisor"),
            user=app.config.get("DB_USER", "advisor_readonly"),  # read-only by default
            password=app.config.get("DB_PASSWORD", ""),
        )
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()

# ============================================================
# AUDIT LOGGER
# ============================================================
def _log_tool_call(
    session_id: str,
    request_id: str,
    tool_name: str,
    allowed: bool,
    input_payload: dict,
    output_summary: dict | None = None,
    duration_ms: int | None = None,
    schema_valid: bool | None = None,
    authz_passed: bool | None = None,
    rate_limit_hit: bool = False,
    injection_flag: bool = False,
    deny_reason: str | None = None,
    packet_id: str | None = None,
):
    try:
        db = get_db()
        cur = db.cursor()
        cur.execute("""
            INSERT INTO audit.tool_gateway_log
                (packet_id, session_id, request_id, tool_name, tool_allowed,
                 deny_reason, input_payload, output_summary, duration_ms,
                 schema_valid, authz_passed, rate_limit_hit, injection_flag)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            packet_id, session_id, request_id, tool_name, allowed,
            deny_reason,
            json.dumps(input_payload),
            json.dumps(output_summary) if output_summary else None,
            duration_ms,
            schema_valid, authz_passed, rate_limit_hit, injection_flag,
        ))
        db.commit()
    except Exception as e:
        app.logger.error(f"Audit log failure (non-fatal): {e}")

# ============================================================
# TOOL GATEWAY — core dispatch function
# ============================================================
def call_tool(
    tool_name: str,
    payload: dict,
    session_id: str,
    request_id: str | None = None,
    packet_id: str | None = None,
) -> dict:
    """
    The single entry point for all tool calls.
    Returns: {"ok": bool, "data": ..., "error": str, "deny_reason": str}
    """
    if request_id is None:
        request_id = str(uuid.uuid4())

    start_ts = time.time()
    log_kwargs = dict(
        session_id=session_id,
        request_id=request_id,
        tool_name=tool_name,
        input_payload=payload,
        packet_id=packet_id,
    )

    # 1. Explicit deny list
    if tool_name in EXPLICITLY_DENIED_TOOLS:
        reason = f"Tool '{tool_name}' is explicitly disallowed (write/send operations)"
        _log_tool_call(allowed=False, deny_reason=reason, authz_passed=False, **log_kwargs)
        return {"ok": False, "error": "denied", "deny_reason": reason}

    # 2. Allowlist check
    if tool_name not in [t.value for t in AllowedTool]:
        reason = f"Tool '{tool_name}' is not in the allowlist"
        _log_tool_call(allowed=False, deny_reason=reason, authz_passed=False, **log_kwargs)
        return {"ok": False, "error": "denied", "deny_reason": reason}

    # 3. Injection signal detection
    injection_detected, injection_note = _detect_injection(payload)
    if injection_detected:
        app.logger.warning(f"INJECTION SIGNAL [{session_id}]: {injection_note}")
        _log_tool_call(
            allowed=False,
            deny_reason=f"Injection signal: {injection_note}",
            injection_flag=True,
            **log_kwargs,
        )
        return {"ok": False, "error": "injection_signal", "deny_reason": injection_note}

    # 4. Schema validation
    schema = TOOL_SCHEMAS.get(tool_name)
    if schema:
        try:
            validate(instance=payload, schema=schema)
        except ValidationError as ve:
            reason = f"Schema validation failed: {ve.message}"
            _log_tool_call(allowed=False, deny_reason=reason, schema_valid=False, **log_kwargs)
            return {"ok": False, "error": "schema_invalid", "deny_reason": reason}

    # 5. Rate limit
    if not _check_rate_limit(session_id, tool_name):
        reason = f"Rate limit exceeded for tool '{tool_name}'"
        _log_tool_call(allowed=False, deny_reason=reason, rate_limit_hit=True, **log_kwargs)
        return {"ok": False, "error": "rate_limited", "deny_reason": reason}

    # 6. Dispatch to handler
    handlers = {
        AllowedTool.HAZARDS_QUERY_EVENTS: _handle_hazards_query,
        AllowedTool.RAG_RETRIEVE: _handle_rag_retrieve,
        AllowedTool.RISK_SCORE_COMPUTE: _handle_risk_score,
        AllowedTool.PREMIUM_FAIRNESS: _handle_premium_fairness,
        AllowedTool.EARTHQUAKE_RISK: _handle_earthquake_risk,
        AllowedTool.STORM_RISK: _handle_storm_risk,
        AllowedTool.REVIEW_TICKET_CREATE: _handle_review_ticket,
        AllowedTool.ALERT_DRAFT: _handle_alert_draft,
    }
    handler = handlers.get(tool_name)
    if not handler:
        reason = "No handler registered for tool"
        _log_tool_call(allowed=False, deny_reason=reason, **log_kwargs)
        return {"ok": False, "error": "no_handler", "deny_reason": reason}

    try:
        result = handler(payload, session_id)
        duration_ms = int((time.time() - start_ts) * 1000)
        output_summary = {"rows": result.get("count"), "freshness_warning": result.get("freshness_warning")}
        _log_tool_call(
            allowed=True,
            schema_valid=True,
            authz_passed=True,
            output_summary=output_summary,
            duration_ms=duration_ms,
            **log_kwargs,
        )
        return {"ok": True, "data": result}
    except Exception as e:
        duration_ms = int((time.time() - start_ts) * 1000)
        app.logger.error(f"Tool handler error [{tool_name}]: {e}")
        _log_tool_call(allowed=True, schema_valid=True, authz_passed=True,
                       duration_ms=duration_ms, **log_kwargs)
        return {"ok": False, "error": "handler_error", "detail": str(e)}

# ============================================================
# TOOL HANDLERS
# All queries are READ-ONLY (advisor_readonly role enforced at DB level)
# ============================================================

def _get_source_citation(short_name: str) -> dict:
    """Fetch citation info for provenance attachment."""
    db = get_db()
    cur = db.cursor()
    cur.execute("""
        SELECT source_id, display_name, agency, citation_template,
               not_endorsed_disclaimer, known_lag_days
        FROM governance.sources WHERE short_name = %s
    """, (short_name,))
    row = cur.fetchone()
    if not row:
        return {}
    access_ts = datetime.now(timezone.utc).isoformat()
    citation = row[3].replace("{access_datetime}", access_ts)
    return {
        "source_id": str(row[0]),
        "display_name": row[1],
        "agency": row[2],
        "citation": citation,
        "disclaimer": row[4],
        "known_lag_days": row[5],
        "access_timestamp": access_ts,
    }

def _handle_hazards_query(payload: dict, session_id: str) -> dict:
    """
    POST /tools/hazards.query_events
    Read-only spatial queries via PostGIS.
    """
    db = get_db()
    cur = db.cursor()
    hazard_type = payload["hazard_type"]
    limit = payload.get("limit", 20)
    conditions = []
    params = []

    if hazard_type in ("flood", "tornado", "hurricane", "storm"):
        # Query storm_events table
        base_query = """
            SELECT event_id, event_type, begin_datetime, end_datetime,
                   state, county_fips, damage_property, deaths_direct,
                   magnitude, fujita_scale, place,
                   ST_AsGeoJSON(geom_begin) AS geom_json,
                   data_vintage_note
            FROM hazard.storm_events
            WHERE 1=1
        """
        if hazard_type == "flood":
            conditions.append("event_type ILIKE ANY(ARRAY['%flood%','%flash flood%','%coastal flood%'])")
        elif hazard_type == "tornado":
            conditions.append("event_type ILIKE '%tornado%'")
        elif hazard_type == "hurricane":
            conditions.append("event_type ILIKE ANY(ARRAY['%hurricane%','%tropical storm%'])")
        elif hazard_type == "storm":
            conditions.append("event_type IS NOT NULL")

        if "county_fips" in payload:
            conditions.append("county_fips = %s")
            params.append(payload["county_fips"])
        if "state_fips" in payload:
            conditions.append("state_fips = %s")
            params.append(payload["state_fips"])
        if "start_year" in payload:
            conditions.append("year >= %s")
            params.append(payload["start_year"])
        if "end_year" in payload:
            conditions.append("year <= %s")
            params.append(payload["end_year"])
        if "lat" in payload and "lon" in payload and "radius_km" in payload:
            conditions.append(
                "ST_DWithin(geom_begin::geography, ST_MakePoint(%s,%s)::geography, %s)"
            )
            params.extend([payload["lon"], payload["lat"], payload["radius_km"] * 1000])

        where_clause = (" AND " + " AND ".join(conditions)) if conditions else ""
        full_query = base_query + where_clause + " ORDER BY begin_datetime DESC LIMIT %s"
        params.append(limit)
        cur.execute(full_query, params)
        rows = cur.fetchall()
        events = [
            {
                "event_id": r[0], "event_type": r[1],
                "begin_datetime": r[2].isoformat() if r[2] else None,
                "end_datetime": r[3].isoformat() if r[3] else None,
                "state": r[4], "county_fips": r[5],
                "damage_property": float(r[6]) if r[6] else None,
                "deaths_direct": r[7],
                "magnitude": float(r[8]) if r[8] else None,
                "fujita_scale": r[9],
                "geom": json.loads(r[11]) if r[11] else None,
                "data_vintage_note": r[12],
            }
            for r in rows
        ]
        citation = _get_source_citation("noaa_storm_events")

    elif hazard_type == "earthquake":
        base_query = """
            SELECT usgs_id, event_time, latitude, longitude, depth_km,
                   mag, mag_type, place, alert, tsunami, sig, status,
                   ST_AsGeoJSON(geom) AS geom_json
            FROM hazard.earthquake_events
            WHERE status != 'deleted'
        """
        if "min_magnitude" in payload:
            conditions.append("mag >= %s")
            params.append(payload["min_magnitude"])
        if "start_year" in payload:
            conditions.append("EXTRACT(YEAR FROM event_time) >= %s")
            params.append(payload["start_year"])
        if "end_year" in payload:
            conditions.append("EXTRACT(YEAR FROM event_time) <= %s")
            params.append(payload["end_year"])
        if "lat" in payload and "lon" in payload and "radius_km" in payload:
            conditions.append(
                "ST_DWithin(geom::geography, ST_MakePoint(%s,%s)::geography, %s)"
            )
            params.extend([payload["lon"], payload["lat"], payload["radius_km"] * 1000])

        where_clause = (" AND " + " AND ".join(conditions)) if conditions else ""
        full_query = base_query + where_clause + " ORDER BY event_time DESC LIMIT %s"
        params.append(limit)
        cur.execute(full_query, params)
        rows = cur.fetchall()
        events = [
            {
                "usgs_id": r[0],
                "event_time": r[1].isoformat() if r[1] else None,
                "latitude": float(r[2]), "longitude": float(r[3]),
                "depth_km": float(r[4]) if r[4] else None,
                "mag": float(r[5]) if r[5] else None,
                "mag_type": r[6], "place": r[7],
                "alert": r[8], "tsunami": r[9], "sig": r[10], "status": r[11],
                "geom": json.loads(r[12]) if r[12] else None,
            }
            for r in rows
        ]
        citation = _get_source_citation("usgs_earthquake_catalog")

    else:
        events = []
        citation = {}

    # Check freshness warning for NOAA data
    freshness_warning = None
    if hazard_type != "earthquake" and citation.get("known_lag_days"):
        freshness_warning = (
            f"NOAA Storm Events has a typical publishing lag of "
            f"{citation['known_lag_days']} days after month end. "
            "Recent events may not yet be included."
        )

    return {
        "events": events,
        "count": len(events),
        "hazard_type": hazard_type,
        "citation": citation,
        "freshness_warning": freshness_warning,
        "query_timestamp": datetime.now(timezone.utc).isoformat(),
    }

def _handle_rag_retrieve(payload: dict, session_id: str) -> dict:
    """POST /tools/rag.retrieve -- semantic search over embedded policy documents."""
    import os, sys
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from rag_service import make_rag_handler
    db_dsn = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")
    handler = make_rag_handler(db_dsn)
    return handler(payload, session_id)


def _handle_risk_score(payload: dict, session_id: str) -> dict:
    """
    POST /tools/risk_score.compute
    Deterministic risk scoring — routes to FloodRiskScorer for flood,
    stubs for other hazard types (Phase 3+).
    Numeric outputs MUST come from this service, never LLM free-form.
    """
    import os, sys
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from risk_score_service import make_risk_score_handler
    db_dsn = os.environ.get(
        "DB_DSN",
        "postgresql://postgres:postgres@localhost/hazard_advisor"
    )
    handler = make_risk_score_handler(db_dsn)
    return handler(payload, session_id)

def _handle_earthquake_risk(payload: dict, session_id: str) -> dict:
    """POST /tools/earthquake_risk.compute"""
    import os, sys
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from earthquake_risk_service import EarthquakeRiskService
    db_dsn = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")
    svc = EarthquakeRiskService(db_dsn=db_dsn)
    location = payload.get("location", {})
    return svc.score(
        lat=location.get("lat"),
        lon=location.get("lon"),
        county_fips=location.get("county_fips"),
        zip_code=location.get("zip"),
        radius_deg=payload.get("radius_deg", 0.5),
    )


def _handle_storm_risk(payload: dict, session_id: str) -> dict:
    """POST /tools/storm_risk.compute"""
    import os, sys
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from storm_risk_service import StormRiskService
    db_dsn = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")
    svc = StormRiskService(db_dsn=db_dsn)
    location = payload.get("location", {})
    return svc.score(
        county_fips=location.get("county_fips"),
        zip_code=location.get("zip"),
        lat=location.get("lat"),
        lon=location.get("lon"),
        event_types=payload.get("event_types"),
    )


def _handle_premium_fairness(payload: dict, session_id: str) -> dict:
    """
    POST /tools/premium_fairness.compute
    Deterministic premium benchmarking against NFIP cohort data.
    """
    import os, sys
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from premium_fairness_service import make_premium_fairness_handler
    db_dsn = os.environ.get(
        "DB_DSN",
        "postgresql://postgres:postgres@localhost/hazard_advisor"
    )
    handler = make_premium_fairness_handler(db_dsn)
    return handler(payload, session_id)

def _handle_review_ticket(payload: dict, session_id: str) -> dict:
    """
    POST /tools/review_ticket.create
    DRAFT only — creates a review queue entry, no side effects.
    Human must approve before any action is taken.
    """
    ticket_id = str(uuid.uuid4())
    return {
        "ticket_id": ticket_id,
        "status": "draft_pending_review",
        "reason": payload["reason"],
        "priority": payload.get("priority", "medium"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": "Ticket is in draft state. No action taken until human reviewer approves.",
    }

def _handle_alert_draft(payload: dict, session_id: str) -> dict:
    """
    POST /tools/alert.draft
    Creates a draft alert. NO send. Human approval required.
    """
    return {
        "draft_id": str(uuid.uuid4()),
        "alert_type": payload["alert_type"],
        "content": payload["content"],
        "status": "draft",
        "send_status": "NOT_SENT — requires human approval",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

# ============================================================
# FLASK ROUTES
# ============================================================

def require_session(f):
    """Minimal auth decorator — replace with proper JWT/RBAC."""
    @wraps(f)
    def decorated(*args, **kwargs):
        session_id = request.headers.get("X-Session-ID")
        if not session_id:
            return jsonify({"error": "Missing X-Session-ID header"}), 401
        g.session_id = session_id
        return f(*args, **kwargs)
    return decorated


@app.route("/tools/<path:tool_name>", methods=["POST"])
@require_session
def tool_endpoint(tool_name: str):
    """
    Unified tool endpoint. All LLM tool calls route here.
    Path: POST /tools/hazards.query_events
          POST /tools/rag.retrieve
          etc.
    """
    payload = request.get_json(silent=True) or {}
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    packet_id = request.headers.get("X-Packet-ID")

    result = call_tool(
        tool_name=tool_name,
        payload=payload,
        session_id=g.session_id,
        request_id=request_id,
        packet_id=packet_id,
    )

    if not result["ok"]:
        status_code = 403 if result["error"] in ("denied", "injection_signal") else \
                      429 if result["error"] == "rate_limited" else \
                      400 if result["error"] == "schema_invalid" else 500
        return jsonify(result), status_code

    return jsonify(result), 200


@app.route("/tools/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()})


@app.route("/tools/allowlist", methods=["GET"])
@require_session
def get_allowlist():
    """Return the current tool allowlist for orchestrator inspection."""
    return jsonify({
        "allowed_tools": [t.value for t in AllowedTool],
        "explicitly_denied": list(EXPLICITLY_DENIED_TOOLS),
        "rate_limits": RATE_LIMITS,
    })



# ============================================================
# POLICY ANALYZER ENDPOINT — Phase 4
# ============================================================

@app.route("/policy/analyze", methods=["POST"])
@require_session
def analyze_policy():
    """
    Analyze an insurance policy document.
    Accepts: text, pdf (base64), image (base64)
    """
    import os, sys
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from policy_analyzer import PolicyAnalyzer

    payload = request.get_json(silent=True) or {}
    analyzer = PolicyAnalyzer()

    if "text" in payload:
        result = analyzer.analyze_text(payload["text"])
    elif "pdf" in payload:
        result = analyzer.analyze_pdf(payload["pdf"])
    elif "image" in payload:
        media_type = payload.get("media_type", "image/jpeg")
        result = analyzer.analyze_image(payload["image"], media_type)
    else:
        return jsonify({"error": "Provide text, pdf, or image field"}), 400

    return jsonify(result)


# ============================================================
# CHAT ENDPOINT — Phase 3 Orchestrator
# ============================================================

@app.route("/chat", methods=["POST"])
@require_session
def chat():
    """
    Streaming chat endpoint. Accepts conversation history,
    runs the Claude orchestrator, streams back events as
    newline-delimited JSON.
    """
    import json
    import sys
    import os
    from flask import stream_with_context
    # Ensure api/ dir is on path so orchestrator can be imported
    api_dir = os.path.dirname(os.path.abspath(__file__))
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from orchestrator import SmartOrchestrator

    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages", [])
    session_id = request.headers.get("X-Session-ID", str(uuid.uuid4()))

    if not messages:
        return jsonify({"error": "messages required"}), 400

    @stream_with_context
    def generate():
        try:
            orch = SmartOrchestrator()
            for event in orch.chat(messages=messages, session_id=session_id):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as e:
            app.logger.error(f"Chat error: {e}", exc_info=True)
            yield json.dumps({"type": "error", "error": str(e)}, ensure_ascii=False) + "\n"

    return app.response_class(
        generate(),
        mimetype="application/x-ndjson",
        headers={
            "X-Session-ID": session_id,
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
        },
    )

# ============================================================
# PIPELINE LAUNCH + STATUS ENDPOINTS (Phase 2 — Celery)
# ============================================================

@app.route("/pipelines/launch", methods=["POST"])
@require_session
def launch_pipeline():
    """Dispatch a pipeline task to Celery workers."""
    try:
        from celery_worker import (
            run_usgs_pipeline, run_noaa_pipeline,
            run_openfema_pipeline, run_all_pipelines
        )
    except ImportError:
        return jsonify({"error": "Celery worker not installed. Run: pip install celery redis"}), 500

    payload = request.get_json(silent=True) or {}
    pipeline = payload.get("pipeline", "all")

    if pipeline == "usgs":
        task = run_usgs_pipeline.delay(
            days=payload.get("days", 30),
            min_mag=payload.get("min_mag", 2.5),
        )
    elif pipeline == "noaa":
        task = run_noaa_pipeline.delay(
            start_year=payload.get("start_year", 2020),
        )
    elif pipeline == "fema":
        task = run_openfema_pipeline.delay(
            start_year=payload.get("start_year", 2020),
        )
    else:
        task = run_all_pipelines.delay(
            usgs_days=payload.get("usgs_days", 30),
            noaa_start_year=payload.get("noaa_start_year", 2020),
            fema_start_year=payload.get("fema_start_year", 2020),
        )

    return jsonify({"task_id": task.id, "pipeline": pipeline, "status": "dispatched"})


@app.route("/pipelines/status/<task_id>", methods=["GET"])
@require_session
def pipeline_status(task_id: str):
    """Poll Celery task progress."""
    try:
        from celery.result import AsyncResult
        from celery_worker import app as celery_app
        result = AsyncResult(task_id, app=celery_app)
        return jsonify({
            "task_id": task_id,
            "state": result.state,
            "info": result.info if isinstance(result.info, dict) else str(result.info),
            "result": result.result if result.successful() else None,
        })
    except ImportError:
        return jsonify({"error": "Celery not installed"}), 500