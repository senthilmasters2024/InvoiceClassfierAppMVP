-- Create missing embedding tables for multi-model support
-- Run this in your PostgreSQL database

-- Create page_embeddings_384 table (for MiniLM model)
CREATE TABLE IF NOT EXISTS page_embeddings_384 (
    id SERIAL PRIMARY KEY,
    page_id INTEGER NOT NULL,
    input_format_id INTEGER NOT NULL REFERENCES input_formats(id),
    embedding_model_id INTEGER NOT NULL REFERENCES embedding_models(id),
    milvus_id BIGINT NOT NULL,
    parameter_set JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    -- Ensure unique combination
    CONSTRAINT unique_page_embedding_384 UNIQUE(page_id, input_format_id, embedding_model_id)
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_pe384_page_id ON page_embeddings_384(page_id);
CREATE INDEX IF NOT EXISTS idx_pe384_format_id ON page_embeddings_384(input_format_id);
CREATE INDEX IF NOT EXISTS idx_pe384_model_id ON page_embeddings_384(embedding_model_id);
CREATE INDEX IF NOT EXISTS idx_pe384_milvus_id ON page_embeddings_384(milvus_id);

-- Create page_embeddings_1536 table (for OpenAI small model) - optional
CREATE TABLE IF NOT EXISTS page_embeddings_1536 (
    id SERIAL PRIMARY KEY,
    page_id INTEGER NOT NULL,
    input_format_id INTEGER NOT NULL REFERENCES input_formats(id),
    embedding_model_id INTEGER NOT NULL REFERENCES embedding_models(id),
    milvus_id BIGINT NOT NULL,
    parameter_set JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT unique_page_embedding_1536 UNIQUE(page_id, input_format_id, embedding_model_id)
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_pe1536_page_id ON page_embeddings_1536(page_id);
CREATE INDEX IF NOT EXISTS idx_pe1536_format_id ON page_embeddings_1536(input_format_id);
CREATE INDEX IF NOT EXISTS idx_pe1536_model_id ON page_embeddings_1536(embedding_model_id);
CREATE INDEX IF NOT EXISTS idx_pe1536_milvus_id ON page_embeddings_1536(milvus_id);

-- Verify tables exist
SELECT
    table_name,
    (SELECT COUNT(*) FROM information_schema.columns WHERE table_name = t.table_name) as column_count
FROM information_schema.tables t
WHERE table_schema = 'public'
AND table_name LIKE 'page_embeddings_%'
ORDER BY table_name;
