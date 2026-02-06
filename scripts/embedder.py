from dotenv import load_dotenv
load_dotenv()

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable

import psycopg2
from psycopg2 import sql
from openai import OpenAI
from psycopg2.extras import Json as PgJson


EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

client = OpenAI()


def pg_params():
    return dict(
        host=os.environ.get("PGHOST", "localhost"),
        port=os.environ.get("PGPORT", "5432"),
        user=os.environ.get("PGUSER", "postgres"),
        password=os.environ.get("PGPASSWORD", "postgres"),
        dbname=os.environ.get("PGDATABASE", "rag_db1"),
    )


def connect(dbname: str):
    p = pg_params()
    p["dbname"] = dbname
    return psycopg2.connect(**p)


def ensure_database_exists(target_db: str):
    maintenance_db = os.environ.get("PGMAINTENANCE_DB", "postgres")
    conn = connect(maintenance_db)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname=%s;", (target_db,))
            if cur.fetchone() is None:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))
    finally:
        conn.close()


SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id     TEXT PRIMARY KEY,
    repo_id      TEXT NOT NULL,
    file_path    TEXT NOT NULL,

    language     TEXT,
    start_line   INTEGER,
    end_line     INTEGER,
    token_count  INTEGER,

    content      TEXT NOT NULL,
    metadata     JSONB,

    embedding    VECTOR({EMBED_DIM}),
    text_vector  TSVECTOR
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding
ON rag_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_text_vector
ON rag_chunks
USING GIN (text_vector);
"""


def ensure_schema(conn):
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()


def embed(text: str):
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def upsert_chunk(conn, doc: Dict):
    content = doc["text"]
    emb = embed(content)

    metadata = {
        "atom_ids": doc.get("atom_ids", []),
        "atom_provenance": doc.get("atom_provenance", []),
        "start_line": doc.get("start_line"),
        "end_line": doc.get("end_line"),
        "token_count": doc.get("token_count"),
        "language": doc.get("language"),
    }

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rag_chunks
              (chunk_id, repo_id, file_path, language, start_line, end_line, token_count,
               content, metadata, embedding, text_vector)
            VALUES
              (%s, %s, %s, %s, %s, %s, %s,
               %s, %s, %s,
               to_tsvector('simple', %s))
            ON CONFLICT (chunk_id) DO UPDATE SET
              repo_id     = EXCLUDED.repo_id,
              file_path   = EXCLUDED.file_path,
              language    = EXCLUDED.language,
              start_line  = EXCLUDED.start_line,
              end_line    = EXCLUDED.end_line,
              token_count = EXCLUDED.token_count,
              content     = EXCLUDED.content,
              metadata    = EXCLUDED.metadata,
              embedding   = EXCLUDED.embedding,
              text_vector = to_tsvector('simple', EXCLUDED.content)
            """,
            (
                doc["chunk_id"],
                doc["repo_id"],
                doc["file_path"],
                doc.get("language"),
                doc.get("start_line"),
                doc.get("end_line"),
                doc.get("token_count"),
                content,
                PgJson(metadata),
                emb,
                content,
            ),
        )
    conn.commit()


def embed_chunks(input_path: Path):
    target_db = pg_params()["dbname"]
    ensure_database_exists(target_db)

    conn = connect(target_db)
    try:
        ensure_schema(conn)
        for doc in iter_jsonl(input_path):
            upsert_chunk(conn, doc)

        with conn.cursor() as cur:
            cur.execute("ANALYZE rag_chunks;")
        conn.commit()
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    embed_chunks(input_path)
    print(f"✅ Done. Embedded chunks from {input_path}")


if __name__ == "__main__":
    main()
