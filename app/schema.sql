CREATE EXTENSION IF NOT EXISTS vector;

-- array_to_string isn't marked IMMUTABLE, which generated columns require.
-- It is immutable for text[], so wrap it.
CREATE OR REPLACE FUNCTION tags_to_text(text[]) RETURNS text
    LANGUAGE sql IMMUTABLE AS $$ SELECT array_to_string($1, ' ') $$;

CREATE TABLE IF NOT EXISTS jobs (
    id           text PRIMARY KEY,          -- "<source>:<source id>"
    source       text NOT NULL,             -- remotive | arbeitnow
    title        text NOT NULL,
    company      text NOT NULL,
    location     text NOT NULL DEFAULT '',
    remote       boolean NOT NULL DEFAULT false,
    tags         text[] NOT NULL DEFAULT '{}',
    description  text NOT NULL,             -- plain text, HTML stripped
    url          text NOT NULL,             -- link back to the source (required by its terms)
    posted_at    timestamptz,
    fetched_at   timestamptz NOT NULL DEFAULT now(),
    active       boolean NOT NULL DEFAULT true,   -- false once the job disappears from its source
    content_hash text NOT NULL,             -- re-embed only when the posting text changes
    embedding    vector(1024),
    -- Keyword side of hybrid search; title weighted above description.
    search_tsv   tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', tags_to_text(tags)), 'B') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'C')
    ) STORED
);

CREATE INDEX IF NOT EXISTS jobs_embedding_idx ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS jobs_search_idx    ON jobs USING gin (search_tsv);
CREATE INDEX IF NOT EXISTS jobs_active_idx    ON jobs (active);
