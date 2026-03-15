"""
RAG Ingestion Pipeline + Retrieval Service — Phase 6
Natural Hazards Insurance Advisor

Ingestion:
  1. Load documents from rag_corpus.py
  2. Chunk text (sliding window, ~400 tokens, 50 token overlap)
  3. Embed locally with sentence-transformers (all-mpnet-base-v2, 768 dims)
     Falls back to PostgreSQL full-text keyword search if model unavailable.
  4. Store in rag.chunks with pgvector

Retrieval:
  1. Embed the query locally
  2. Cosine similarity search via pgvector
  3. Filter by doc_type if specified
  4. Return top-k chunks with metadata

Setup:
  pip install sentence-transformers
  python3 api/rag_service.py ingest   # downloads model (~420MB) on first run
"""

import hashlib
import logging
import os
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")

# Chunk settings
CHUNK_SIZE_CHARS = 1200    # ~400 tokens
CHUNK_OVERLAP_CHARS = 200  # ~65 tokens overlap

# sentence-transformers model — runs locally, no API key needed
EMBEDDING_MODEL = "all-mpnet-base-v2"  # 768 dims, good quality/speed tradeoff
EMBEDDING_DIMS = 768

# Module-level model cache — load once, reuse across requests
_st_model = None

def _get_model():
    """Lazy-load the sentence-transformers model (downloads ~420MB on first use)."""
    global _st_model
    if _st_model is not None:
        return _st_model
    try:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading sentence-transformers model: {EMBEDDING_MODEL}")
        _st_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Model loaded successfully")
        return _st_model
    except ImportError:
        logger.warning("sentence-transformers not installed. Run: pip install sentence-transformers")
        return None
    except Exception as e:
        logger.warning(f"Failed to load model: {e}")
        return None


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    doc_type: str
    section_title: str
    chunk_text: str
    chunk_index: int
    similarity: float
    source_url: Optional[str]


# ============================================================
# EMBEDDING — sentence-transformers (local, no API key)
# ============================================================

def get_embedding(text: str) -> Optional[list[float]]:
    """Get embedding vector using local sentence-transformers model."""
    model = _get_model()
    if model is None:
        return None
    try:
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()
    except Exception as e:
        logger.warning(f"Embedding failed: {e}. Falling back to keyword search.")
        return None


def get_embeddings_batch(texts: list[str]) -> list[Optional[list[float]]]:
    """Embed a batch of texts using local sentence-transformers model."""
    model = _get_model()
    if model is None:
        return [None] * len(texts)
    try:
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
        return [v.tolist() for v in vecs]
    except Exception as e:
        logger.warning(f"Batch embedding failed: {e}")
        return [None] * len(texts)


# ============================================================
# CHUNKING
# ============================================================

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_CHARS,
               overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    text = text.strip()
    if not text:
        return []

    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) <= chunk_size:
            current += " " + sentence if current else sentence
        else:
            if current:
                chunks.append(current.strip())
                # Keep overlap — last N chars of current chunk
                overlap_text = current[-overlap:] if len(current) > overlap else current
                current = overlap_text + " " + sentence
            else:
                # Single sentence longer than chunk_size — just add it
                chunks.append(sentence.strip())
                current = ""

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c) > 50]  # filter trivially short chunks


# ============================================================
# INGESTION PIPELINE
# ============================================================

class RAGIngestionPipeline:

    def __init__(self, db_dsn: str = DB_DSN):
        self.db_dsn = db_dsn

    def _get_conn(self):
        return psycopg2.connect(
            self.db_dsn,
            cursor_factory=psycopg2.extras.RealDictCursor
        )

    def ingest_all(self, use_embeddings: bool = True) -> dict:
        """Ingest all documents from rag_corpus.py."""
        # Import corpus
        corpus_dir = os.path.dirname(os.path.abspath(__file__))
        if corpus_dir not in sys.path:
            sys.path.insert(0, corpus_dir)
        from rag_corpus import DOCUMENTS

        results = {"docs_ingested": 0, "chunks_ingested": 0, "errors": []}

        for doc_def in DOCUMENTS:
            try:
                doc_result = self.ingest_document(doc_def, use_embeddings=use_embeddings)
                results["docs_ingested"] += 1
                results["chunks_ingested"] += doc_result["chunks_ingested"]
                logger.info(f"Ingested {doc_def['short_name']}: {doc_result['chunks_ingested']} chunks")
            except Exception as e:
                logger.error(f"Failed to ingest {doc_def['short_name']}: {e}")
                results["errors"].append({"doc": doc_def["short_name"], "error": str(e)})

        return results

    def ingest_document(self, doc_def: dict, use_embeddings: bool = True) -> dict:
        """Ingest a single document definition."""
        conn = self._get_conn()
        cur = conn.cursor()

        try:
            # Upsert document record
            cur.execute("""
                INSERT INTO rag.documents
                    (short_name, display_name, doc_type, source_url, effective_date, version)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (short_name) DO UPDATE SET
                    display_name = EXCLUDED.display_name,
                    doc_type = EXCLUDED.doc_type,
                    source_url = EXCLUDED.source_url,
                    effective_date = EXCLUDED.effective_date,
                    version = EXCLUDED.version,
                    ingested_at = NOW()
                RETURNING doc_id
            """, (
                doc_def["short_name"],
                doc_def["display_name"],
                doc_def["doc_type"],
                doc_def.get("source_url"),
                doc_def.get("effective_date"),
                doc_def.get("version"),
            ))
            doc_id = cur.fetchone()["doc_id"]

            # Delete existing chunks for re-ingestion
            cur.execute("DELETE FROM rag.chunks WHERE doc_id = %s", (doc_id,))

            # Process sections → chunks
            all_chunks = []
            for section in doc_def.get("sections", []):
                section_title = section.get("title", "")
                text = section.get("text", "").strip()
                chunks = chunk_text(text)
                for chunk in chunks:
                    all_chunks.append({
                        "doc_id": doc_id,
                        "section_title": section_title,
                        "chunk_text": chunk,
                    })

            # Get embeddings in batches
            chunk_texts = [c["chunk_text"] for c in all_chunks]
            if use_embeddings:
                # Embed all chunks in one batch
                embeddings = get_embeddings_batch(chunk_texts)
            else:
                embeddings = [None] * len(all_chunks)

            # Insert chunks
            chunk_count = 0
            for i, (chunk_def, embedding) in enumerate(zip(all_chunks, embeddings)):
                # Format embedding for pgvector
                if embedding:
                    # Ensure it matches EMBEDDING_DIMS
                    emb_str = "[" + ",".join(str(x) for x in embedding) + "]"
                else:
                    emb_str = None

                cur.execute("""
                    INSERT INTO rag.chunks
                        (doc_id, chunk_index, chunk_text, embedding, section_title, token_count)
                    VALUES (%s, %s, %s, %s::vector, %s, %s)
                """, (
                    chunk_def["doc_id"],
                    i,
                    chunk_def["chunk_text"],
                    emb_str,
                    chunk_def["section_title"],
                    len(chunk_def["chunk_text"]) // 4,  # rough token estimate
                ))
                chunk_count += 1

            # Update total_chunks on document
            cur.execute(
                "UPDATE rag.documents SET total_chunks = %s WHERE doc_id = %s",
                (chunk_count, doc_id)
            )

            conn.commit()
            return {"doc_id": str(doc_id), "chunks_ingested": chunk_count}

        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()


# ============================================================
# RETRIEVAL SERVICE
# ============================================================

class RAGRetrievalService:

    def __init__(self, db_dsn: str = DB_DSN):
        self.db_dsn = db_dsn

    def _get_conn(self):
        return psycopg2.connect(
            self.db_dsn,
            cursor_factory=psycopg2.extras.RealDictCursor
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_types: list[str] = None,
        doc_names: list[str] = None,
        min_similarity: float = 0.3,
    ) -> list[dict]:
        """
        Retrieve top-k chunks relevant to query.
        Falls back to keyword search if embeddings are unavailable.
        """
        # Try vector search first
        query_embedding = get_embedding(query)

        if query_embedding:
            results = self._vector_search(
                query_embedding, top_k, doc_types, doc_names, min_similarity
            )
        else:
            # Fallback: keyword search
            logger.info("Using keyword fallback search (no embeddings)")
            results = self._keyword_search(query, top_k, doc_types, doc_names)

        return results

    def _vector_search(
        self, embedding: list[float], top_k: int,
        doc_types: list, doc_names: list, min_similarity: float
    ) -> list[dict]:
        conn = self._get_conn()
        cur = conn.cursor()

        emb_str = "[" + ",".join(str(x) for x in embedding) + "]"

        conditions = ["c.embedding IS NOT NULL"]
        params = []

        if doc_types:
            placeholders = ",".join(["%s"] * len(doc_types))
            conditions.append(f"d.doc_type IN ({placeholders})")
            params.extend(doc_types)

        if doc_names:
            placeholders = ",".join(["%s"] * len(doc_names))
            conditions.append(f"d.short_name IN ({placeholders})")
            params.extend(doc_names)

        where = " AND ".join(conditions)

        # Build params: emb (for SELECT), filter params, emb (for WHERE), min_sim, emb (for ORDER), top_k
        query_params = [emb_str] + params + [emb_str, min_similarity, emb_str, top_k]
        cur.execute(f"""
            SELECT
                c.chunk_id::text,
                c.doc_id::text,
                d.display_name as doc_name,
                d.doc_type,
                d.source_url,
                c.section_title,
                c.chunk_text,
                c.chunk_index,
                1 - (c.embedding <=> %s::vector) as similarity
            FROM rag.chunks c
            JOIN rag.documents d ON c.doc_id = d.doc_id
            WHERE {where}
              AND 1 - (c.embedding <=> %s::vector) >= %s
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """, query_params)

        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def _keyword_search(
        self, query: str, top_k: int,
        doc_types: list, doc_names: list
    ) -> list[dict]:
        """Simple keyword search fallback using PostgreSQL full-text search."""
        conn = self._get_conn()
        cur = conn.cursor()

        # Convert query to tsquery (OR of keywords for better recall)
        keywords = re.sub(r'[^\w\s]', '', query).lower().split()
        stop_words = {'is', 'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in',
                      'for', 'my', 'do', 'does', 'are', 'be', 'with', 'there'}
        keywords = [k for k in keywords if k not in stop_words and len(k) > 2]
        ts_query = " | ".join(keywords[:15]) if keywords else "flood"

        conditions = ["to_tsvector('english', c.chunk_text) @@ to_tsquery('english', %s)"]
        params = [ts_query]

        if doc_types:
            placeholders = ",".join(["%s"] * len(doc_types))
            conditions.append(f"d.doc_type IN ({placeholders})")
            params.extend(doc_types)

        if doc_names:
            placeholders = ",".join(["%s"] * len(doc_names))
            conditions.append(f"d.short_name IN ({placeholders})")
            params.extend(doc_names)

        where = " AND ".join(conditions)

        cur.execute(f"""
            SELECT
                c.chunk_id::text,
                c.doc_id::text,
                d.display_name as doc_name,
                d.doc_type,
                d.source_url,
                c.section_title,
                c.chunk_text,
                c.chunk_index,
                ts_rank(to_tsvector('english', c.chunk_text),
                        to_tsquery('english', %s)) as similarity
            FROM rag.chunks c
            JOIN rag.documents d ON c.doc_id = d.doc_id
            WHERE {where}
            ORDER BY similarity DESC
            LIMIT %s
        """, params + [ts_query, top_k])

        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def format_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into a context string for the LLM."""
        if not chunks:
            return "No relevant policy documents found."

        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("doc_name", "Unknown")
            section = chunk.get("section_title", "")
            text = chunk.get("chunk_text", "")
            sim = chunk.get("similarity", 0)

            header = f"[Source {i}: {source}"
            if section:
                header += f" — {section}"
            header += f" (relevance: {sim:.2f})]"

            parts.append(f"{header}\n{text}")

        return "\n\n---\n\n".join(parts)


def make_rag_handler(db_dsn: str):
    """Drop-in handler for tool_gateway.py _handle_rag_retrieve()"""
    service = RAGRetrievalService(db_dsn=db_dsn)

    def handler(payload: dict, session_id: str) -> dict:
        query = payload.get("query", "")
        if not query:
            return {"ok": False, "error": "query is required"}

        top_k = min(int(payload.get("top_k", 5)), 10)
        doc_types = payload.get("doc_types")
        doc_names = payload.get("doc_names")

        chunks = service.retrieve(
            query=query,
            top_k=top_k,
            doc_types=doc_types,
            doc_names=doc_names,
        )

        context = service.format_context(chunks)

        return {
            "ok": True,
            "query": query,
            "chunks_retrieved": len(chunks),
            "context": context,
            "chunks": [
                {
                    "doc_name": c["doc_name"],
                    "section": c.get("section_title"),
                    "similarity": round(float(c.get("similarity", 0)), 3),
                    "excerpt": c["chunk_text"][:200] + "..." if len(c["chunk_text"]) > 200 else c["chunk_text"],
                    "source_url": c.get("source_url"),
                }
                for c in chunks
            ],
            "disclaimer": (
                "This information is retrieved from reference documents and is for "
                "educational purposes only. Policy terms vary — always verify with "
                "your actual policy documents and a licensed insurance professional."
            )
        }

    return handler


if __name__ == "__main__":
    import argparse, json
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser("ingest")
    ingest_parser.add_argument("--db-dsn", default=DB_DSN)
    ingest_parser.add_argument("--no-embeddings", action="store_true")

    query_parser = subparsers.add_parser("query")
    query_parser.add_argument("--db-dsn", default=DB_DSN)
    query_parser.add_argument("query", nargs="+")

    args = parser.parse_args()

    if args.command == "ingest":
        pipeline = RAGIngestionPipeline(db_dsn=args.db_dsn)
        result = pipeline.ingest_all(use_embeddings=not args.no_embeddings)
        print(json.dumps(result, indent=2, default=str))

    elif args.command == "query":
        service = RAGRetrievalService(db_dsn=args.db_dsn)
        query = " ".join(args.query)
        chunks = service.retrieve(query=query, top_k=3)
        for c in chunks:
            print(f"\n[{c['doc_name']} — {c.get('section_title', '')}] sim={c.get('similarity', 0):.3f}")
            print(c["chunk_text"][:400])
