-- ============================================================
-- RAG Schema Migration — Phase 6
-- Natural Hazards Insurance Advisor
--
-- Requires: pgvector extension
-- Install: CREATE EXTENSION vector;
--
-- Tables:
--   rag.documents        — source document registry
--   rag.chunks           — chunked text with embeddings
--
-- Index: IVFFlat for approximate nearest neighbor search
-- Embedding model: text-embedding-3-small (1536 dims)
-- ============================================================

-- Enable pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- Create RAG schema
CREATE SCHEMA IF NOT EXISTS rag;

-- ============================================================
-- RAG: DOCUMENT REGISTRY
-- Each row = one source document (PDF, webpage, policy form)
-- ============================================================
CREATE TABLE IF NOT EXISTS rag.documents (
    doc_id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    short_name          TEXT NOT NULL UNIQUE,
    display_name        TEXT NOT NULL,
    doc_type            TEXT NOT NULL CHECK (doc_type IN (
                            'nfip_policy', 'homeowner_policy', 'auto_policy',
                            'fema_guidance', 'state_regulation', 'user_uploaded',
                            'general_guidance', 'glossary'
                        )),
    source_url          TEXT,
    effective_date      DATE,
    version             TEXT,
    total_chunks        INTEGER DEFAULT 0,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata            JSONB DEFAULT '{}'
);

-- ============================================================
-- RAG: CHUNKS
-- Each row = one chunk of text + its embedding vector
-- ============================================================
CREATE TABLE IF NOT EXISTS rag.chunks (
    chunk_id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    doc_id              UUID NOT NULL REFERENCES rag.documents(doc_id) ON DELETE CASCADE,
    chunk_index         INTEGER NOT NULL,        -- position within document
    chunk_text          TEXT NOT NULL,           -- the actual text
    embedding           vector(1536),            -- text-embedding-3-small
    token_count         INTEGER,
    section_title       TEXT,                    -- e.g. "Article III - Coverage"
    page_number         INTEGER,
    metadata            JSONB DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, chunk_index)
);

-- ============================================================
-- INDEXES
-- ============================================================

-- IVFFlat index for fast approximate nearest neighbor search
-- lists = sqrt(total_rows) is a good starting point
-- For ~5000 chunks: lists = 70
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON rag.chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 50);

-- Filtering indexes
CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON rag.chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_section_idx ON rag.chunks(section_title);
CREATE INDEX IF NOT EXISTS documents_doc_type_idx ON rag.documents(doc_type);
CREATE INDEX IF NOT EXISTS documents_short_name_idx ON rag.documents(short_name);

-- ============================================================
-- GRANTS
-- ============================================================
GRANT USAGE ON SCHEMA rag TO advisor_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA rag TO advisor_readonly;
GRANT USAGE ON SCHEMA rag TO pipeline_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA rag TO pipeline_writer;