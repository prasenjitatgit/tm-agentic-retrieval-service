-- Reference DDL only. The service does NOT create tables at runtime.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS query_response_cache (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    raw_query       TEXT NOT NULL,
    query_embedding vector(1536) NOT NULL,
    cached_response JSONB NOT NULL,
    doc_id          UUID NOT NULL,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_by      VARCHAR(100) NOT NULL,
    updated_by      VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id        UUID DEFAULT gen_random_uuid() NOT NULL,
    doc_id          VARCHAR(100) NOT NULL,
    content         TEXT NOT NULL,
    page_no         INT4,
    created_at      TIMESTAMPTZ DEFAULT NOW() NOT NULL,
    created_by      VARCHAR(100) NOT NULL,
    CONSTRAINT document_chunks_pkey PRIMARY KEY (chunk_id),
    CONSTRAINT fk_documents FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);

CREATE TABLE IF NOT EXISTS embeddings (
    embedding_id    UUID DEFAULT gen_random_uuid() NOT NULL,
    chunk_id        UUID NOT NULL,
    vector          VECTOR(1024) NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW() NOT NULL,
    created_by      VARCHAR(100) NOT NULL,
    CONSTRAINT embeddings_pkey PRIMARY KEY (embedding_id),
    CONSTRAINT embeddings_chunk_id_key UNIQUE (chunk_id),
    CONSTRAINT fk_document_chunks FOREIGN KEY (chunk_id) REFERENCES document_chunks(chunk_id)
);
