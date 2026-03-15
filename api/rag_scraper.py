"""
RAG Corpus Scraper
Natural Hazards Insurance Advisor

Fetches web pages, extracts clean text, sections it, and ingests
into the RAG corpus alongside the hand-written documents.

Usage:
  # Scrape all configured sources
  DB_DSN="..." python3 api/rag_scraper.py scrape

  # Scrape a single URL
  DB_DSN="..." python3 api/rag_scraper.py scrape-url "https://example.com/page"

  # List scraped documents
  DB_DSN="..." python3 api/rag_scraper.py list

  # Remove a scraped document
  DB_DSN="..." python3 api/rag_scraper.py remove "short_name"
"""

import hashlib
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import psycopg2
import psycopg2.extras
import requests

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")

# ============================================================
# SCRAPE SOURCES
# Curated list of authoritative insurance guidance pages
# ============================================================

SCRAPE_SOURCES = [

    # Insurance Information Institute — these pages are publicly accessible
    {
        "url": "https://www.iii.org/article/spotlight-on-catastrophe-insurance",
        "short_name": "iii_catastrophe_overview",
        "display_name": "III — Catastrophe Insurance Overview",
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    },
    {
        "url": "https://www.iii.org/fact-statistic/facts-statistics-flood-insurance",
        "short_name": "iii_flood_stats",
        "display_name": "III — Flood Insurance Facts and Statistics",
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    },
    {
        "url": "https://www.iii.org/fact-statistic/facts-statistics-earthquakes-and-economic-losses",
        "short_name": "iii_earthquake_stats",
        "display_name": "III — Earthquake Facts and Statistics",
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    },
    {
        "url": "https://www.iii.org/fact-statistic/facts-statistics-wildfires",
        "short_name": "iii_wildfire_stats",
        "display_name": "III — Wildfire Facts and Statistics",
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    },
    {
        "url": "https://www.iii.org/fact-statistic/facts-statistics-hurricanes",
        "short_name": "iii_hurricane_stats",
        "display_name": "III — Hurricane Facts and Statistics",
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    },

    # FEMA FloodSmart — consumer-facing, lighter than fema.gov main site
    {
        "url": "https://www.floodsmart.gov/flood-insurance",
        "short_name": "floodsmart_basics",
        "display_name": "FloodSmart — Flood Insurance Basics",
        "doc_type": "fema_guidance",
        "section_strategy": "headings",
    },
    {
        "url": "https://www.floodsmart.gov/whats-covered",
        "short_name": "floodsmart_coverage",
        "display_name": "FloodSmart — What Flood Insurance Covers",
        "doc_type": "fema_guidance",
        "section_strategy": "headings",
    },
    {
        "url": "https://www.floodsmart.gov/flood-map-zone",
        "short_name": "floodsmart_zones",
        "display_name": "FloodSmart — Flood Map Zones Explained",
        "doc_type": "fema_guidance",
        "section_strategy": "headings",
    },

    # CEA — correct URLs
    {
        "url": "https://www.earthquakeauthority.com/who-we-are",
        "short_name": "cea_about",
        "display_name": "California Earthquake Authority — About CEA",
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    },

    # NAIC consumer guidance
    {
        "url": "https://content.naic.org/article/consumer-insight-flood-insurance",
        "short_name": "naic_flood_consumer",
        "display_name": "NAIC — Consumer Guide to Flood Insurance",
        "doc_type": "general_guidance",
        "section_strategy": "paragraphs",
    },
]


# ============================================================
# HTML EXTRACTION
# ============================================================

def _extract_text_beautifulsoup(html: str, url: str) -> Optional[str]:
    """Extract main content text from HTML using BeautifulSoup."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        logger.error("BeautifulSoup not installed. Run: pip install beautifulsoup4 lxml")
        return None

    soup = BeautifulSoup(html, "lxml")

    # Remove noise elements
    for tag in soup.find_all([
        "nav", "header", "footer", "aside", "script", "style",
        "noscript", "iframe", "form", "button", "input",
        "advertisement", "cookie-banner",
    ]):
        tag.decompose()

    # Also remove by class/id patterns
    for tag in soup.find_all(True):
        if not hasattr(tag, 'attrs') or tag.attrs is None:
            continue
        classes = " ".join(tag.get("class", []))
        tag_id = tag.get("id", "")
        noise_patterns = [
            "nav", "menu", "footer", "sidebar", "cookie", "banner",
            "popup", "modal", "ad-", "advertisement", "social",
            "share", "comment", "related", "breadcrumb",
        ]
        if any(p in classes.lower() or p in tag_id.lower() for p in noise_patterns):
            tag.decompose()

    # Try to find main content area
    main_content = (
        soup.find("main") or
        soup.find("article") or
        soup.find(id=re.compile(r"(content|main|article|body)", re.I)) or
        soup.find(class_=re.compile(r"(content|main|article|body)", re.I)) or
        soup.find("body")
    )

    if not main_content:
        return soup.get_text(separator="\n", strip=True)

    return main_content.get_text(separator="\n", strip=True)


def _clean_text(text: str) -> str:
    """Clean extracted text — remove excessive whitespace, fix encoding."""
    if not text:
        return ""
    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" \n", "\n", text)
    # Remove very short lines (navigation remnants)
    lines = [l for l in text.split("\n") if len(l.strip()) > 20 or l.strip() == ""]
    text = "\n".join(lines)
    # Remove duplicate blank lines again after filtering
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_sections_by_headings(text: str, doc_name: str) -> list[dict]:
    """
    Split text into sections using heading patterns.
    Returns list of {title, text} dicts.
    """
    # Patterns that look like headings (all caps line, or line ending with colon)
    heading_pattern = re.compile(
        r"^(?:[A-Z][A-Z\s\-\&\/]{10,}|.{5,50}:)\s*$",
        re.MULTILINE
    )

    sections = []
    last_pos = 0
    last_title = f"{doc_name} — Introduction"

    for match in heading_pattern.finditer(text):
        # Save previous section
        section_text = text[last_pos:match.start()].strip()
        if len(section_text) > 100:
            sections.append({
                "title": last_title,
                "text": section_text,
            })
        last_title = match.group().strip().rstrip(":")
        last_pos = match.end()

    # Last section
    remaining = text[last_pos:].strip()
    if len(remaining) > 100:
        sections.append({
            "title": last_title,
            "text": remaining,
        })

    # If no sections found, treat as single section
    if not sections:
        sections = [{"title": doc_name, "text": text}]

    return sections


def _split_into_sections_by_paragraphs(text: str, doc_name: str, max_section_chars: int = 2000) -> list[dict]:
    """
    Split text into sections by paragraph groups.
    Used when heading detection doesn't work well.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
    sections = []
    current_text = ""
    section_num = 1

    for para in paragraphs:
        if len(current_text) + len(para) > max_section_chars and current_text:
            sections.append({
                "title": f"{doc_name} — Part {section_num}",
                "text": current_text.strip(),
            })
            section_num += 1
            current_text = para + "\n\n"
        else:
            current_text += para + "\n\n"

    if current_text.strip():
        sections.append({
            "title": f"{doc_name} — Part {section_num}",
            "text": current_text.strip(),
        })

    return sections if sections else [{"title": doc_name, "text": text}]


# ============================================================
# SCRAPER
# ============================================================

def scrape_url(
    url: str,
    display_name: str,
    section_strategy: str = "headings",
    timeout: int = 15,
    delay: float = 1.0,
) -> Optional[dict]:
    """
    Fetch a URL and extract structured text for RAG ingestion.

    Returns a document dict compatible with rag_service ingest format:
    {
        "short_name": ...,
        "display_name": ...,
        "doc_type": ...,
        "source_url": ...,
        "sections": [{"title": ..., "text": ...}, ...]
    }
    """
    logger.info(f"Fetching: {url}")
    time.sleep(delay)  # polite crawling

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; HazardAdvisorBot/1.0; "
            "Educational insurance research tool)"
        ),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to fetch {url}: {e}")
        return None

    # Extract text
    text = _extract_text_beautifulsoup(resp.text, url)
    if not text:
        logger.warning(f"No text extracted from {url}")
        return None

    text = _clean_text(text)

    if len(text) < 200:
        logger.warning(f"Too little text extracted from {url} ({len(text)} chars)")
        return None

    logger.info(f"Extracted {len(text)} chars from {url}")

    # Split into sections
    if section_strategy == "headings":
        sections = _split_into_sections_by_headings(text, display_name)
    else:
        sections = _split_into_sections_by_paragraphs(text, display_name)

    # Filter out very short sections
    sections = [s for s in sections if len(s["text"]) > 100]

    logger.info(f"Split into {len(sections)} sections")
    return sections


# ============================================================
# INGEST SCRAPED DOCS INTO RAG
# ============================================================

def ingest_scraped_document(
    source: dict,
    sections: list[dict],
    use_embeddings: bool = True,
) -> int:
    """
    Ingest a scraped document into rag.documents and rag.chunks.
    Returns number of chunks inserted.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rag_service import RAGIngestionPipeline

    pipeline = RAGIngestionPipeline(db_dsn=DB_DSN)

    doc = {
        "short_name": source["short_name"],
        "display_name": source["display_name"],
        "doc_type": source.get("doc_type", "general_guidance"),
        "source_url": source["url"],
        "effective_date": "2024-01-01",
        "version": "scraped",
        "sections": sections,
    }

    result = pipeline.ingest_document(doc, use_embeddings=use_embeddings)
    return result.get("chunks_ingested", 0)


# ============================================================
# CLI
# ============================================================

def _get_conn():
    conn = psycopg2.connect(DB_DSN)
    conn.autocommit = False
    psycopg2.extras.register_uuid()
    return conn


def cmd_scrape(sources: list[dict] = None, use_embeddings: bool = True):
    """Scrape all configured sources and ingest into RAG."""
    sources = sources or SCRAPE_SOURCES
    total_chunks = 0
    failed = []

    for source in sources:
        try:
            sections = scrape_url(
                url=source["url"],
                display_name=source["display_name"],
                section_strategy=source.get("section_strategy", "headings"),
            )
            if not sections:
                logger.warning(f"Skipping {source['short_name']} — no content extracted")
                failed.append(source["short_name"])
                continue

            chunks = ingest_scraped_document(source, sections, use_embeddings)
            total_chunks += chunks
            logger.info(f"✓ {source['short_name']}: {len(sections)} sections, {chunks} chunks")

        except Exception as e:
            import traceback
            logger.error(f"✗ {source['short_name']}: {e}\n{traceback.format_exc()}")
            failed.append(source["short_name"])

    print(f"\nDone. {total_chunks} chunks ingested.")
    if failed:
        print(f"Failed: {', '.join(failed)}")


def cmd_scrape_url(url: str, use_embeddings: bool = True):
    """Scrape a single URL and ingest."""
    parsed = urlparse(url)
    short_name = f"scraped_{hashlib.md5(url.encode()).hexdigest()[:8]}"
    display_name = parsed.netloc + parsed.path

    source = {
        "url": url,
        "short_name": short_name,
        "display_name": display_name,
        "doc_type": "general_guidance",
        "section_strategy": "headings",
    }

    sections = scrape_url(url=url, display_name=display_name)
    if not sections:
        print("No content extracted.")
        return

    conn = _get_conn()
    chunks = ingest_scraped_document(source, sections, use_embeddings)
    conn.close()
    print(f"Ingested {len(sections)} sections, {chunks} chunks from {url}")


def cmd_list():
    """List all documents in the RAG corpus."""
    conn = _get_conn()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("""
        SELECT d.short_name, d.display_name, d.doc_type, d.source_url,
               COUNT(c.id) as chunk_count
        FROM rag.documents d
        LEFT JOIN rag.chunks c ON c.doc_id = d.id
        GROUP BY d.id
        ORDER BY d.doc_type, d.short_name
    """)
    rows = cur.fetchall()
    conn.close()

    print(f"\n{'SHORT NAME':<40} {'TYPE':<20} {'CHUNKS':>6}  DISPLAY NAME")
    print("-" * 100)
    for r in rows:
        print(f"{r['short_name']:<40} {r['doc_type']:<20} {r['chunk_count']:>6}  {r['display_name'][:50]}")
    print(f"\nTotal: {len(rows)} documents")


def cmd_remove(short_name: str):
    """Remove a document from the RAG corpus."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("""
        DELETE FROM rag.chunks
        WHERE doc_id IN (SELECT id FROM rag.documents WHERE short_name = %s)
    """, (short_name,))
    deleted_chunks = cur.rowcount
    cur.execute("DELETE FROM rag.documents WHERE short_name = %s", (short_name,))
    deleted_docs = cur.rowcount
    conn.commit()
    conn.close()
    print(f"Removed {deleted_docs} document(s) and {deleted_chunks} chunks for '{short_name}'")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "scrape"

    if cmd == "scrape":
        cmd_scrape()
    elif cmd == "scrape-url" and len(sys.argv) > 2:
        cmd_scrape_url(sys.argv[2])
    elif cmd == "list":
        cmd_list()
    elif cmd == "remove" and len(sys.argv) > 2:
        cmd_remove(sys.argv[2])
    else:
        print(__doc__)