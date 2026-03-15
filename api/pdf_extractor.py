"""
PDF Policy Extractor — pdfplumber stage
Natural Hazards Insurance Advisor — Phase 9

Replaces the raw base64 PDF pass-through in policy_analyzer.py with a
structured extraction stage using pdfplumber. The extractor:

  1. Parses the PDF with pdfplumber (text + table extraction)
  2. Cleans and sections the text (by page and detected heading)
  3. Identifies key insurance fields via regex pre-pass
     (policy number, dates, coverage limits, deductibles)
  4. Returns a structured PreParsedPolicy that the Claude stage
     then enriches — so Claude never has to parse raw PDF bytes

Benefits vs. raw PDF pass-through:
  - Works on scanned PDFs via OCR fallback (pytesseract)
  - Extracts tables reliably (coverage schedules, declarations page)
  - Smaller token count sent to Claude (structured text, not raw bytes)
  - Deterministic field extraction for machine-readable fields

Install:
    pip install pdfplumber pytesseract Pillow
    # For OCR: brew install tesseract  (macOS)
    #          apt-get install tesseract-ocr  (Linux)

Usage:
    from pdf_extractor import extract_policy_pdf
    result = extract_policy_pdf(pdf_bytes)
    print(result.text_for_claude)   # cleaned text ready for LLM
    print(result.detected_fields)   # regex-extracted fields
"""

import base64
import io
import json
import logging
import re
from dataclasses import dataclass, field, asdict
from typing import Optional

logger = logging.getLogger(__name__)

# Try pdfplumber; soft-fail if not installed
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("pdfplumber not installed. Run: pip install pdfplumber")

# Try pytesseract for OCR fallback
try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


# ── DATA CLASSES ─────────────────────────────────────────────
@dataclass
class ExtractedTable:
    page_number: int
    caption: Optional[str]
    rows: list[list[str]]          # raw cell strings
    as_text: str                    # formatted for LLM context


@dataclass
class DetectedFields:
    """Regex-extracted machine-readable fields from the PDF."""
    policy_number:     Optional[str] = None
    policy_start_date: Optional[str] = None
    policy_end_date:   Optional[str] = None
    insurer_name:      Optional[str] = None
    insured_name:      Optional[str] = None
    property_address:  Optional[str] = None
    building_limit:    Optional[float] = None
    contents_limit:    Optional[float] = None
    liability_limit:   Optional[float] = None
    building_deductible:  Optional[float] = None
    contents_deductible:  Optional[float] = None
    annual_premium:    Optional[float] = None
    policy_type:       Optional[str] = None     # flood, homeowner, etc.


@dataclass
class PreParsedPolicy:
    """Structured output from the pdfplumber stage."""
    num_pages:         int
    extraction_method: str          # "pdfplumber", "ocr", "text_passthrough"
    full_text:         str          # raw concatenated text (all pages)
    pages:             list[str]    # per-page text
    tables:            list[ExtractedTable]
    detected_fields:   DetectedFields
    text_for_claude:   str          # cleaned, section-labelled text for LLM
    warnings:          list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# ── REGEX PATTERNS ───────────────────────────────────────────
_POLICY_NUMBER_RE = re.compile(
    r'(?:policy\s*(?:number|no\.?|#)\s*[:.]?\s*)([A-Z0-9\-]{4,20})',
    re.IGNORECASE
)
_DATE_RE = re.compile(
    r'(?:effective|inception|expir(?:ation|y)|renewal|from|to)\s*(?:date)?\s*[:.]?\s*'
    r'(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\w+ \d{1,2},?\s*\d{4})',
    re.IGNORECASE
)
_MONEY_RE = re.compile(r'\$\s?([\d,]+(?:\.\d{2})?)')
_BUILDING_LIMIT_RE = re.compile(
    r'(?:building|dwelling|structure)\s*(?:coverage|limit|amount)\s*[:.]?\s*\$\s*([\d,]+)',
    re.IGNORECASE
)
_CONTENTS_LIMIT_RE = re.compile(
    r'(?:contents?|personal\s*property)\s*(?:coverage|limit|amount)\s*[:.]?\s*\$\s*([\d,]+)',
    re.IGNORECASE
)
_DEDUCTIBLE_RE = re.compile(
    r'(?:deductible)\s*[:.]?\s*\$\s*([\d,]+)',
    re.IGNORECASE
)
_PREMIUM_RE = re.compile(
    r'(?:annual\s*premium|total\s*premium|premium\s*due)\s*[:.]?\s*\$\s*([\d,]+(?:\.\d{2})?)',
    re.IGNORECASE
)
_INSURER_RE = re.compile(
    r'(?:company|insurer|underwriter|carrier)\s*[:.]?\s*([A-Z][A-Za-z &,\.]+(?:Insurance|Indemnity|Mutual|Life|Group|Co\.|Inc\.)[A-Za-z ,\.]*)',
    re.IGNORECASE
)
_FLOOD_SIGNALS = re.compile(r'\b(?:NFIP|flood\s*insurance|Standard\s*Flood|SFIP|Zone\s+[AVX]E?)\b', re.IGNORECASE)
_HOMEOWNER_SIGNALS = re.compile(r'\b(?:HO-[0-9]|homeowner|dwelling\s*form|DP-[0-9])\b', re.IGNORECASE)
_EARTHQUAKE_SIGNALS = re.compile(r'\b(?:earthquake|seismic|CEA)\b', re.IGNORECASE)
_WILDFIRE_SIGNALS = re.compile(r'\b(?:wildfire|FAIR\s*Plan|California\s*FAIR)\b', re.IGNORECASE)

HEADING_RE = re.compile(
    r'^(?:[A-Z][A-Z\s&/\-]{3,50}|(?:SECTION|PART|ARTICLE)\s+[IVX\d]+[\.\s])\s*$',
    re.MULTILINE
)


def _parse_money(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", ""))
    except Exception:
        return None


# ── CORE EXTRACTOR ───────────────────────────────────────────
def extract_policy_pdf(pdf_source) -> PreParsedPolicy:
    """
    Extract structured content from a policy PDF.

    Args:
        pdf_source: bytes, base64 string, or file path (str)

    Returns:
        PreParsedPolicy with full text, tables, detected fields,
        and a cleaned text_for_claude ready for the LLM stage.
    """
    # Normalise input to bytes
    if isinstance(pdf_source, str):
        # Could be base64 or a file path
        try:
            pdf_bytes = base64.b64decode(pdf_source)
        except Exception:
            with open(pdf_source, "rb") as f:
                pdf_bytes = f.read()
    elif isinstance(pdf_source, (bytes, bytearray)):
        pdf_bytes = bytes(pdf_source)
    else:
        raise ValueError("pdf_source must be bytes, base64 str, or file path")

    if not PDFPLUMBER_AVAILABLE:
        return _text_passthrough(pdf_bytes)

    try:
        return _extract_with_pdfplumber(pdf_bytes)
    except Exception as e:
        logger.warning(f"pdfplumber extraction failed: {e}. Falling back.")
        return _text_passthrough(pdf_bytes)


def _extract_with_pdfplumber(pdf_bytes: bytes) -> PreParsedPolicy:
    warnings: list[str] = []
    pages_text: list[str] = []
    all_tables: list[ExtractedTable] = []

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        num_pages = len(pdf.pages)

        for page_num, page in enumerate(pdf.pages, 1):
            # Extract text
            text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""

            # If text is empty/sparse, try OCR
            if len(text.strip()) < 50 and TESSERACT_AVAILABLE:
                try:
                    img = page.to_image(resolution=200).original
                    text = pytesseract.image_to_string(img)
                    warnings.append(f"Page {page_num}: used OCR fallback (low text density)")
                except Exception as ocr_e:
                    warnings.append(f"Page {page_num}: OCR failed ({ocr_e})")

            pages_text.append(text)

            # Extract tables
            for tbl in page.extract_tables():
                if not tbl or len(tbl) < 2:
                    continue
                # Clean cells
                cleaned = [
                    [str(cell or "").strip() for cell in row]
                    for row in tbl
                ]
                # Format as text
                col_widths = [
                    max(len(r[i]) for r in cleaned if i < len(r))
                    for i in range(len(cleaned[0]))
                ]
                rows_fmt = []
                for row in cleaned:
                    row_str = "  ".join(
                        str(cell).ljust(col_widths[i] if i < len(col_widths) else 10)
                        for i, cell in enumerate(row)
                    )
                    rows_fmt.append(row_str)

                all_tables.append(ExtractedTable(
                    page_number=page_num,
                    caption=None,
                    rows=cleaned,
                    as_text="\n".join(rows_fmt),
                ))

    full_text = "\n\n".join(pages_text)

    # Warn if very short
    if len(full_text.strip()) < 200:
        warnings.append("Extracted text is very short — may be a scanned/image PDF")

    detected = _detect_fields(full_text)
    text_for_claude = _build_claude_context(pages_text, all_tables, detected)

    return PreParsedPolicy(
        num_pages=num_pages,
        extraction_method="pdfplumber" + (" + ocr_fallback" if any("OCR" in w for w in warnings) else ""),
        full_text=full_text,
        pages=pages_text,
        tables=all_tables,
        detected_fields=detected,
        text_for_claude=text_for_claude,
        warnings=warnings,
    )


def _text_passthrough(pdf_bytes: bytes) -> PreParsedPolicy:
    """Minimal fallback when pdfplumber is unavailable."""
    # Return base64 for Claude's native PDF understanding
    b64 = base64.b64encode(pdf_bytes).decode()
    return PreParsedPolicy(
        num_pages=0,
        extraction_method="text_passthrough",
        full_text="",
        pages=[],
        tables=[],
        detected_fields=DetectedFields(),
        text_for_claude=f"[PDF — {len(pdf_bytes)} bytes, base64 encoded for direct model parsing]",
        warnings=["pdfplumber not available; using native PDF pass-through"],
    )


# ── FIELD DETECTION ──────────────────────────────────────────
def _detect_fields(text: str) -> DetectedFields:
    f = DetectedFields()

    m = _POLICY_NUMBER_RE.search(text)
    if m: f.policy_number = m.group(1).strip()

    m = _BUILDING_LIMIT_RE.search(text)
    if m: f.building_limit = _parse_money(m.group(1))

    m = _CONTENTS_LIMIT_RE.search(text)
    if m: f.contents_limit = _parse_money(m.group(1))

    m = _PREMIUM_RE.search(text)
    if m: f.annual_premium = _parse_money(m.group(1))

    # Multiple deductibles — take first two
    deductibles = [_parse_money(m.group(1)) for m in _DEDUCTIBLE_RE.finditer(text)]
    deductibles = [d for d in deductibles if d and d > 0]
    if len(deductibles) >= 1: f.building_deductible = deductibles[0]
    if len(deductibles) >= 2: f.contents_deductible = deductibles[1]

    # Date extraction — first two matches
    dates = [m.group(1) for m in _DATE_RE.finditer(text)]
    if len(dates) >= 1: f.policy_start_date = dates[0]
    if len(dates) >= 2: f.policy_end_date = dates[1]

    m = _INSURER_RE.search(text)
    if m: f.insurer_name = m.group(1).strip()

    # Policy type detection
    if _FLOOD_SIGNALS.search(text):
        f.policy_type = "flood"
    elif _EARTHQUAKE_SIGNALS.search(text):
        f.policy_type = "earthquake"
    elif _WILDFIRE_SIGNALS.search(text):
        f.policy_type = "wildfire"
    elif _HOMEOWNER_SIGNALS.search(text):
        f.policy_type = "homeowner"

    return f


# ── CLAUDE CONTEXT BUILDER ───────────────────────────────────
def _build_claude_context(pages: list[str], tables: list[ExtractedTable],
                           detected: DetectedFields) -> str:
    sections = []

    # Pre-extracted fields summary (helps Claude focus)
    field_lines = []
    d = detected
    if d.policy_number:    field_lines.append(f"Policy Number: {d.policy_number}")
    if d.insurer_name:     field_lines.append(f"Insurer: {d.insurer_name}")
    if d.policy_type:      field_lines.append(f"Policy Type (detected): {d.policy_type}")
    if d.policy_start_date: field_lines.append(f"Start Date: {d.policy_start_date}")
    if d.policy_end_date:  field_lines.append(f"End Date: {d.policy_end_date}")
    if d.building_limit:   field_lines.append(f"Building Limit (detected): ${d.building_limit:,.2f}")
    if d.contents_limit:   field_lines.append(f"Contents Limit (detected): ${d.contents_limit:,.2f}")
    if d.building_deductible: field_lines.append(f"Deductible (detected): ${d.building_deductible:,.2f}")
    if d.annual_premium:   field_lines.append(f"Annual Premium (detected): ${d.annual_premium:,.2f}")

    if field_lines:
        sections.append("=== PRE-EXTRACTED FIELDS (verify against full text below) ===\n"
                         + "\n".join(field_lines))

    # Tables (compact representation)
    if tables:
        tbl_text = []
        for t in tables[:8]:  # limit to first 8 tables
            tbl_text.append(f"[Table on page {t.page_number}]\n{t.as_text}")
        sections.append("=== EXTRACTED TABLES ===\n" + "\n\n".join(tbl_text))

    # Full text by page
    page_sections = []
    for i, page_text in enumerate(pages, 1):
        if page_text.strip():
            page_sections.append(f"--- Page {i} ---\n{page_text.strip()}")
    sections.append("=== FULL DOCUMENT TEXT ===\n" + "\n\n".join(page_sections))

    return "\n\n".join(sections)


# ── CONVENIENCE WRAPPER ──────────────────────────────────────
def extract_from_base64(b64_string: str) -> PreParsedPolicy:
    """Convenience wrapper for the tool gateway."""
    return extract_policy_pdf(b64_string)


def extract_from_file(path: str) -> PreParsedPolicy:
    with open(path, "rb") as f:
        return extract_policy_pdf(f.read())


# ── CLI ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pdf_extractor.py <pdf_file>")
        sys.exit(1)
    logging.basicConfig(level=logging.INFO)
    result = extract_from_file(sys.argv[1])
    print(f"Pages: {result.num_pages}")
    print(f"Method: {result.extraction_method}")
    print(f"Tables found: {len(result.tables)}")
    print(f"Warnings: {result.warnings}")
    print("\nDetected fields:")
    print(json.dumps(asdict(result.detected_fields), indent=2))
    print("\n--- Text for Claude (first 2000 chars) ---")
    print(result.text_for_claude[:2000])