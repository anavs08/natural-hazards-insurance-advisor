"""
Policy Document Analyzer
Natural Hazards Insurance Advisor — Phase 4

Accepts insurance policy documents via:
  - Plain text (pasted)
  - PDF (base64 encoded)
  - Image (base64 encoded)

Uses Claude to extract structured insurance information:
  - Coverage limits & types
  - Exclusions
  - Deductibles & waiting periods
  - Premium details
  - Key dates
  - Coverage gaps relative to common risks

DESIGN: Claude does the extraction (it's good at document parsing),
but the output is structured and validated before being returned.
The advisor then uses this structured output to answer specific questions.
"""

import base64
import json
import logging
import os
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from typing import Optional

import anthropic as _anthropic

def _call_with_retry(client, **kwargs):
    """Call client.messages.create with exponential backoff on 429."""
    for attempt in range(4):
        try:
            return client.messages.create(**kwargs)
        except _anthropic.RateLimitError:
            if attempt < 3:
                wait = 15 * (attempt + 1)  # 15s, 30s, 45s
                logger.warning(f"Rate limit hit, retrying in {wait}s (attempt {attempt+1}/4)")
                time.sleep(wait)
            else:
                raise

import anthropic

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# ============================================================
# EXTRACTION PROMPT
# ============================================================
EXTRACTION_PROMPT = """You are a precise insurance document parser. Extract structured information from this insurance policy document.

Return ONLY a valid JSON object with this exact structure — no preamble, no markdown, no explanation:

{
  "policy_type": "flood|homeowner|renter|auto|other|unknown",
  "insurer": "company name or null",
  "policy_number": "policy number or null",
  "policy_period": {
    "start": "YYYY-MM-DD or null",
    "end": "YYYY-MM-DD or null"
  },
  "insured_property": {
    "address": "full address or null",
    "property_type": "single_family|condo|rental|commercial|other|null",
    "year_built": null
  },
  "coverages": [
    {
      "name": "coverage name (e.g. Building Coverage, Contents Coverage, Loss of Use)",
      "limit": 0.00,
      "deductible": 0.00,
      "description": "brief description"
    }
  ],
  "total_coverage": 0.00,
  "annual_premium": 0.00,
  "deductibles": {
    "standard": 0.00,
    "hurricane": null,
    "flood": null,
    "all_other": null,
    "notes": "any deductible notes"
  },
  "waiting_period_days": null,
  "exclusions": [
    "list of key exclusions as strings"
  ],
  "coverage_gaps": [
    "list of important things NOT covered that are commonly needed"
  ],
  "key_conditions": [
    "list of important conditions, requirements, or limitations"
  ],
  "endorsements": [
    "list of any endorsements or riders"
  ],
  "flood_zone": "flood zone if mentioned or null",
  "nfip_policy": true or false,
  "raw_notes": "any important information that doesn't fit above"
}

Rules:
- Use null for missing values, not empty strings
- Dollar amounts as numbers (no $ signs)
- Dates as YYYY-MM-DD strings
- Be conservative — only extract what's clearly stated
- For coverage gaps, compare against standard homeowner/flood risks
- Flag if flood damage is excluded (very common and important)
- Flag if sewer backup is excluded
- Flag if earth movement is excluded"""


# ============================================================
# POLICY ANALYZER
# ============================================================
class PolicyAnalyzer:

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    def analyze_text(self, policy_text: str) -> dict:
        """Analyze plain text policy."""
        if len(policy_text) < 50:
            return {"ok": False, "error": "Policy text too short — please paste more content"}

        try:
            response = _call_with_retry(self.client,
                model="claude-haiku-4-5-20251001",
                max_tokens=2000,
                messages=[{
                    "role": "user",
                    "content": f"{EXTRACTION_PROMPT}\n\n---POLICY DOCUMENT---\n{policy_text[:12000]}"
                }]
            )
            raw = response.content[0].text.strip()
            return self._parse_and_validate(raw)
        except Exception as e:
            logger.error(f"Policy text analysis failed: {e}")
            return {"ok": False, "error": str(e)}

    def analyze_pdf(self, pdf_base64: str) -> dict:
        """
        Analyze PDF policy document.

        For large PDFs (>10 pages), uses pdfplumber to extract text first,
        then sends only the extracted text to Claude — staying well under
        the 30,000 token/minute rate limit.

        Falls back to raw PDF pass-through for short documents where
        pdfplumber is unavailable.
        """
        import base64 as _b64
        import io

        pdf_bytes = _b64.b64decode(pdf_base64)

        # Try pdfplumber text extraction first
        try:
            import pdfplumber
            extracted = self._extract_text_pdfplumber(pdf_bytes)
            if extracted and len(extracted) > 200:
                logger.info(f"pdfplumber extracted {len(extracted)} chars — using text mode")
                return self.analyze_text(extracted)
        except ImportError:
            logger.info("pdfplumber not available — falling back to raw PDF")
        except Exception as e:
            logger.warning(f"pdfplumber failed: {e} — falling back to raw PDF")

        # Fallback: raw PDF (only safe for short docs)
        logger.info("Using raw PDF pass-through")
        try:
            response = _call_with_retry(self.client,
                model="claude-haiku-4-5-20251001",
                max_tokens=2000,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_base64,
                            }
                        },
                        {
                            "type": "text",
                            "text": EXTRACTION_PROMPT
                        }
                    ]
                }]
            )
            raw = response.content[0].text.strip()
            return self._parse_and_validate(raw)
        except Exception as e:
            logger.error(f"Policy PDF analysis failed: {e}")
            return {"ok": False, "error": str(e)}

    def _extract_text_pdfplumber(self, pdf_bytes: bytes) -> str:
        """
        Extract text from PDF using pdfplumber.

        Strategy for large documents:
        - Always include first 3 pages (declarations / summary)
        - Always include last 2 pages (endorsements / signatures)
        - For middle pages, include any page containing key insurance terms
        - Cap total output at ~12,000 chars (~3,000 tokens) to stay under rate limits
        """
        import pdfplumber
        import io
        import re

        KEY_TERMS = re.compile(
            r'\b(coverage|deductible|exclusion|premium|limit|flood|earthquake|'
            r'hurricane|wildfire|liability|dwelling|contents|loss of use|ALE|'
            r'waiting period|endorsement|declarations|insured|insurer|policy number|'
            r'effective date|expiration|NFIP|HO-3|HO-6|replacement cost)\b',
            re.IGNORECASE
        )

        pages_text = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            total_pages = len(pdf.pages)
            logger.info(f"PDF has {total_pages} pages")

            priority_pages = set()
            # Always include first 3 and last 2
            for i in range(min(3, total_pages)):
                priority_pages.add(i)
            for i in range(max(0, total_pages - 2), total_pages):
                priority_pages.add(i)

            # Scan all pages, flag those with key terms
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if i in priority_pages or KEY_TERMS.search(text):
                    pages_text.append(f"--- Page {i+1} of {total_pages} ---\n{text.strip()}")

        full_text = "\n\n".join(pages_text)

        # Cap at ~12,000 chars to keep well under token limit
        if len(full_text) > 12000:
            full_text = full_text[:12000] + "\n\n[... document truncated for token efficiency ...]"

        logger.info(f"Extracted {len(full_text)} chars from {len(pages_text)} relevant pages")
        return full_text

    def analyze_image(self, image_base64: str, media_type: str = "image/jpeg") -> dict:
        """Analyze image of policy document."""
        try:
            response = _call_with_retry(self.client,
                model="claude-haiku-4-5-20251001",
                max_tokens=2000,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_base64,
                            }
                        },
                        {
                            "type": "text",
                            "text": EXTRACTION_PROMPT
                        }
                    ]
                }]
            )
            raw = response.content[0].text.strip()
            return self._parse_and_validate(raw)
        except Exception as e:
            logger.error(f"Policy image analysis failed: {e}")
            return {"ok": False, "error": str(e)}

    def _parse_and_validate(self, raw: str) -> dict:
        """Parse JSON response and add metadata."""
        # Strip markdown fences if present
        clean = raw
        if clean.startswith("```"):
            clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        if clean.endswith("```"):
            clean = clean.rsplit("```", 1)[0]
        clean = clean.strip()

        try:
            data = json.loads(clean)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}\nRaw: {raw[:500]}")
            return {"ok": False, "error": f"Could not parse extraction output: {e}"}

        # Add metadata
        data["ok"] = True
        data["analyzed_at"] = datetime.now(timezone.utc).isoformat()
        data["analyzer_version"] = "1.0.0"
        data["disclaimer"] = (
            "This analysis is automatically extracted and may contain errors. "
            "Always verify coverage details with your insurer or a licensed agent."
        )

        # Add summary flags for common issues
        data["flags"] = self._generate_flags(data)

        return data

    def _generate_flags(self, policy: dict) -> list[dict]:
        """Generate actionable flags for common coverage issues."""
        flags = []
        exclusions_text = " ".join(
            str(e).lower() for e in policy.get("exclusions", [])
        )
        gaps_text = " ".join(
            str(g).lower() for g in policy.get("coverage_gaps", [])
        )
        combined = exclusions_text + " " + gaps_text

        # Flood exclusion
        if "flood" in combined or policy.get("nfip_policy") is False:
            if policy.get("policy_type") in ("homeowner", "renter"):
                flags.append({
                    "severity": "high",
                    "category": "coverage_gap",
                    "title": "Flood Damage Not Covered",
                    "detail": (
                        "Standard homeowner/renter policies do not cover flood damage. "
                        "You need a separate NFIP or private flood insurance policy."
                    ),
                })

        # Sewer backup
        if "sewer" in combined or "backup" in combined:
            flags.append({
                "severity": "medium",
                "category": "coverage_gap",
                "title": "Sewer/Water Backup May Not Be Covered",
                "detail": (
                    "Sewer backup and water damage from outside drains is commonly excluded. "
                    "A separate endorsement is usually available."
                ),
            })

        # Replacement cost vs ACV
        if "actual cash value" in combined or "acv" in combined:
            flags.append({
                "severity": "medium",
                "category": "coverage_type",
                "title": "Actual Cash Value (Not Replacement Cost)",
                "detail": (
                    "Your policy pays depreciated value, not full replacement cost. "
                    "Consider upgrading to replacement cost coverage."
                ),
            })

        # High deductible
        deductible = policy.get("deductibles", {}).get("standard", 0) or 0
        if deductible and float(deductible) > 5000:
            flags.append({
                "severity": "medium",
                "category": "deductible",
                "title": f"High Deductible: ${deductible:,.0f}",
                "detail": (
                    "Your deductible is above average. You would pay this amount "
                    "out-of-pocket before insurance coverage begins."
                ),
            })

        # Waiting period
        waiting = policy.get("waiting_period_days")
        if waiting and int(waiting) > 0:
            flags.append({
                "severity": "info",
                "category": "timing",
                "title": f"{waiting}-Day Waiting Period",
                "detail": (
                    f"Coverage doesn't take effect for {waiting} days after purchase. "
                    "Don't wait until a storm is approaching to buy flood insurance."
                ),
            })

        # Low coverage
        total = policy.get("total_coverage", 0) or 0
        if total and float(total) < 100_000:
            flags.append({
                "severity": "medium",
                "category": "coverage_amount",
                "title": f"Low Total Coverage: ${float(total):,.0f}",
                "detail": (
                    "Your total coverage may be insufficient to fully rebuild "
                    "after a major loss. Consider whether coverage limits match "
                    "your property's replacement cost."
                ),
            })

        return flags