create extension if not exists vector;

create table documents (
    id bigint generated always as identity primary key,
    source_path text not null unique,
    doc_type text not null,
    title text not null,
    metadata jsonb not null default '{}',
    created_at timestamptz not null default now()
);

create table chunks (
    id bigint generated always as identity primary key,
    document_id bigint not null references documents(id) on delete cascade,
    ord int not null,
    text text not null,
    tsv tsvector generated always as (to_tsvector('english', text)) stored,
    embedding vector(384),
    metadata jsonb not null default '{}',
    unique (document_id, ord)
);

create index chunks_tsv_idx on chunks using gin (tsv);
create index chunks_embedding_idx on chunks using hnsw (embedding vector_cosine_ops);
create index chunks_document_id_idx on chunks (document_id);
