"""
Index chunks for hybrid search:  <folder>/chunks.jsonl  ->  Postgres table `chunks` (pgvector)

  * every chunk is stored with its metadata and its OpenAI embedding (of `text` = context line + body)
  * re-running for the same document replaces that document's rows
  * keyword search (BM25) is built by search.py from the stored text, using tokenize() below

Needs:  pip install openai "psycopg[binary]" numpy rank-bm25 snowballstemmer
        DATABASE_URL=postgresql://user:pass@host:5432/db   (database with the pgvector extension available)
        OPENAI_API_KEY                                      (environment or .env file)
Usage:  python index.py parsed/docling/tata [--model text-embedding-3-large] [--dimensions 1536]
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import psycopg
import snowballstemmer

STEMMER = snowballstemmer.stemmer("english")

BATCH = 100         
HNSW_MAX_DIMS = 2000    


def load_env():
    try:
        from dotenv import load_dotenv                          #
        load_dotenv()
    except ImportError:
        pass


def tokenize(text):
    """Lower-case, stemmed words and numbers for BM25 ('nuts' -> 'nut', 'changing' -> 'chang').
    Same function must be used for queries (search.py imports it)."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())      # 18,000 -> 18000
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)          # keeps 4.15, 0.5, m16, 75w
    return [STEMMER.stemWord(w) if w.isalpha() else w for w in words]   # codes and numbers unchanged


def embed(texts, model, dimensions=None):
    """OpenAI embeddings for a list of texts, in batches; returns an (n, d) float32 array, rows normalised."""
    from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError, InternalServerError
    load_env()
    client, vectors = OpenAI(), []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        for attempt in range(5):
            try:
                kwargs = {"dimensions": dimensions} if dimensions else {}
                res = client.embeddings.create(model=model, input=batch, **kwargs)
                break
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
                # only temporary errors are retried; a wrong key or model fails at once
                if attempt == 4:
                    raise
                print(f"  retry {attempt + 1} after error: {e}")
                time.sleep(2 ** attempt)
        vectors += [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
        if len(texts) > 1:
            print(f"  embedded {min(i + BATCH, len(texts))}/{len(texts)}")
    v = np.asarray(vectors, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def as_vector(v):
    """numpy row -> pgvector text literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def connect():
    load_env()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("Set DATABASE_URL, e.g. postgresql://postgres:postgres@localhost:5432/rag")
    return psycopg.connect(url)


def create_table(conn, dims):
    """Table + indexes on first use; refuses a table made for another vector size."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS chunks (
        id text PRIMARY KEY, doc text NOT NULL, text text NOT NULL, body text, context text,
        section_path text[], heading text, pdf_pages int[], printed_pages text[], type text,
        images text[], tokens int, prev_id text, next_id text, model text NOT NULL,
        embedding vector({dims}) NOT NULL)""")
    have = conn.execute("""SELECT format_type(atttypid, atttypmod) FROM pg_attribute
                           WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'""").fetchone()[0]
    if have != f"vector({dims})":
        raise SystemExit(f"Table chunks holds {have}, these embeddings have {dims} dims: "
                         f"use the same --model/--dimensions as before, or drop the table.")
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc)")
    if dims <= HNSW_MAX_DIMS:
        conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops)")


def build_index(folder, model, dimensions=None):
    chunks = [json.loads(l) for l in open(Path(folder) / "chunks.jsonl", encoding="utf-8")]
    vectors = embed([c["text"] for c in chunks], model, dimensions)
    doc = chunks[0]["doc"]
    with connect() as conn:                                     # one transaction: all rows or none
        create_table(conn, vectors.shape[1])
        conn.execute("DELETE FROM chunks WHERE doc = %s", (doc,))
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, doc, text, body, context, section_path, heading, pdf_pages,
                       printed_pages, type, images, tokens, prev_id, next_id, model, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)""",
                [(c["id"], c["doc"], c["text"], c["body"], c["context"], c["section_path"], c["heading"],
                  c["pdf_pages"], c["printed_pages"], c["type"], c["images"], c["tokens"], c["prev_id"],
                  c["next_id"], model, as_vector(v)) for c, v in zip(chunks, vectors)])
    return dict(doc=doc, count=len(chunks), model=model, dimensions=int(vectors.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder holding chunks.jsonl")
    ap.add_argument("--model", default="text-embedding-3-large")
    ap.add_argument("--dimensions", type=int, help="shorter vectors (e.g. 1536); default: model's full size")
    a = ap.parse_args()
    t = time.time()
    m = build_index(a.folder, a.model, a.dimensions)
    print(f"{m['count']} chunks of '{m['doc']}' stored in Postgres with {m['model']} "
          f"({m['dimensions']} dims) in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()