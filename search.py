"""
Hybrid search over chunks stored in Postgres by index.py:
  1. BM25 keyword search (built in memory from the stored text) + pgvector similarity search
  2. merged with Reciprocal Rank Fusion (RRF)
  3. reranked with a cross-encoder (BGE reranker): it reads the query and each chunk together and gives
     a relevance score 0-1; chunks below the threshold are dropped (no hits = not in the documents)

Needs:  DATABASE_URL and OPENAI_API_KEY (environment or .env), as for index.py
        pip install sentence-transformers     (the reranker model, ~2.3 GB, downloads on first use)
Usage:  python search.py "wheel nut torque" [--doc tata] [--top 5] [--threshold 0.2] [--no-rerank]
In code:
    s = Searcher(doc="tata")            # doc=None searches every indexed document
    for hit in s.search("wheel nut torque", top=5): print(hit["context"], hit["rerank_score"])
"""
import argparse

import numpy as np
from rank_bm25 import BM25Okapi

from index import as_vector, connect, embed, tokenize

CANDIDATES = 20     # results taken from each search before merging
RRF_K = 60          # standard RRF constant: score = sum of 1 / (RRF_K + rank)
RERANK_POOL = 20    # merged results the reranker reads
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
THRESHOLD = 0.2     # minimum reranker score (0-1) to keep a chunk; tune it on the eval set
FIELDS = ("id, doc, text, context, body, section_path, heading, pdf_pages, printed_pages, type, images, "
          "prev_id, next_id")


class Searcher:
    _reranker = None                    # loaded once, on the first reranked search

    def __init__(self, doc=None):
        self.conn = connect()
        self.doc = doc
        rows = self.conn.execute("SELECT id, text, model, vector_dims(embedding) FROM chunks"
                                 + (" WHERE doc = %s" if doc else "") + " ORDER BY id",
                                 (doc,) if doc else ()).fetchall()
        if not rows:
            raise SystemExit(f"No chunks indexed{' for ' + doc if doc else ''} - run index.py first")
        models = {(r[2], r[3]) for r in rows}
        if len(models) > 1:
            raise SystemExit(f"Documents indexed with different models {models}: re-index them with one model")
        (self.model, self.dims), = models
        self.ids = [r[0] for r in rows]
        self.bm25 = BM25Okapi([tokenize(r[1]) for r in rows])

    def keyword(self, query):
        """Chunk ids ranked by BM25, best first (only chunks sharing a word with the query)."""
        scores = self.bm25.get_scores(tokenize(query))
        best = [i for i in np.argsort(-scores)[:CANDIDATES] if scores[i] > 0]
        return [self.ids[i] for i in best], {self.ids[i]: float(scores[i]) for i in best}

    def vector(self, query):
        """Chunk ids ranked by cosine similarity to the query embedding, best first."""
        q = as_vector(embed([query], self.model, self.dims)[0])
        rows = self.conn.execute(
            "SELECT id, 1 - (embedding <=> %s::vector) FROM chunks"
            + (" WHERE doc = %s" if self.doc else "") + " ORDER BY embedding <=> %s::vector LIMIT %s",
            (q, self.doc, q, CANDIDATES) if self.doc else (q, q, CANDIDATES)).fetchall()
        return [r[0] for r in rows], {r[0]: float(r[1]) for r in rows}

    def rerank(self, query, texts):
        """Relevance 0-1 of each text for the query (cross-encoder reads both together)."""
        if Searcher._reranker is None:
            from sentence_transformers import CrossEncoder
            Searcher._reranker = CrossEncoder(RERANK_MODEL, max_length=512)
        scores = np.asarray(Searcher._reranker.predict([(query, t) for t in texts]), dtype=float)
        if scores.min() < 0 or scores.max() > 1:            # raw logits -> 0-1
            scores = 1 / (1 + np.exp(-scores))
        return scores

    def search(self, query, top=5, rerank=True, threshold=THRESHOLD):
        kw, kw_scores = self.keyword(query)
        vec, vec_scores = self.vector(query)
        fused = {}
        for ranked in (kw, vec):
            for rank, cid in enumerate(ranked, 1):
                fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        pool = sorted(fused, key=fused.get, reverse=True)[:RERANK_POOL if rerank else top]
        cols = [c.strip() for c in FIELDS.split(",")]
        rows = {r[0]: dict(zip(cols, r)) for r in
                self.conn.execute(f"SELECT {FIELDS} FROM chunks WHERE id = ANY(%s)", (pool,)).fetchall()}
        hits = [dict(rows[cid], score=round(fused[cid], 4),
                     keyword_rank=kw.index(cid) + 1 if cid in kw else None,
                     keyword_score=round(kw_scores.get(cid, 0.0), 2),
                     vector_rank=vec.index(cid) + 1 if cid in vec else None,
                     vector_score=round(vec_scores.get(cid, 0.0), 3)) for cid in pool]
        if rerank and hits:
            for h, s in zip(hits, self.rerank(query, [h["text"] for h in hits])):
                h["rerank_score"] = round(float(s), 3)
            hits = sorted((h for h in hits if h["rerank_score"] >= threshold),
                          key=lambda h: h["rerank_score"], reverse=True)
        return hits[:top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--doc", help="search one document (its folder name, e.g. tata); default: all")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="minimum reranker score 0-1")
    ap.add_argument("--no-rerank", action="store_true", help="skip the reranker (hybrid search only)")
    a = ap.parse_args()
    hits = Searcher(a.doc).search(a.query, a.top, rerank=not a.no_rerank, threshold=a.threshold)
    if not hits:
        print(f"No chunk scored above the threshold ({a.threshold}): the documents may not answer this.")
    for n, h in enumerate(hits, 1):
        found = [f"keyword #{h['keyword_rank']}" if h["keyword_rank"] else "",
                 f"vector #{h['vector_rank']}" if h["vector_rank"] else ""]
        score = f"rerank {h['rerank_score']}" if "rerank_score" in h else f"rrf {h['score']}"
        print(f"\n{n}. [{score}] {h['context']}   ({', '.join(x for x in found if x)})")
        if h["images"]:
            print("   images:", ", ".join(h["images"]))
        print("   " + " ".join(h["body"].split())[:300])


if __name__ == "__main__":
    main()