CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    team            text NOT NULL CHECK (team IN ('all', 'hr', 'finance')),
    source_date     date NOT NULL,
    version         text NOT NULL,
    source_filename text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS document_sections (
    doc_id          text NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section_id      text NOT NULL,
    ordinal         integer NOT NULL CHECK (ordinal >= 1),
    chapter_heading text NOT NULL,
    section_heading text NOT NULL,
    body            text NOT NULL CHECK (length(btrim(body)) > 0),
    keyword_vector  tsvector NOT NULL,
    embedding       vector(768) NOT NULL,
    PRIMARY KEY (doc_id, section_id),
    UNIQUE (doc_id, ordinal)
);

CREATE INDEX IF NOT EXISTS documents_team_idx ON documents(team);
CREATE INDEX IF NOT EXISTS sections_keyword_gin
    ON document_sections USING gin(keyword_vector);

CREATE TABLE IF NOT EXISTS index_metadata (
    singleton       boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    build_id        uuid NOT NULL,
    published_at    timestamptz NOT NULL,
    embedding_model text NOT NULL,
    model_digest    text NOT NULL,
    embedding_dim   integer NOT NULL CHECK (embedding_dim = 768),
    chunking_mode   text NOT NULL CHECK (chunking_mode IN ('subsection', 'chapter')),
    document_count  integer NOT NULL CHECK (document_count > 0),
    section_count   integer NOT NULL CHECK (section_count > 0)
);