-- Migration: fix embedding column dims for sentence-transformers
-- all-mpnet-base-v2 produces 768-dimensional vectors
-- Run: psql postgresql://postgres:postgres@localhost/hazard_advisor -f sql/003_fix_embedding_dims.sql

-- Drop index first (required before column type change)
DROP INDEX IF EXISTS rag.chunks_embedding_idx;

-- Change column to 768 dims
ALTER TABLE rag.chunks
    ALTER COLUMN embedding TYPE vector(768)
    USING NULL;   -- wipe existing embeddings (wrong dims anyway)

-- Recreate IVFFlat index
CREATE INDEX chunks_embedding_idx
    ON rag.chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 50);

SELECT 'embedding column now vector(768)' AS status;