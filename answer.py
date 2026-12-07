"""
Answer a question from the indexed documents, with citations:
  search.py (hybrid search + reranker)  ->  top chunks  ->  OpenAI model writes the answer from them only
  -> every fact cited as [n]  ->  each [n] mapped to document, section, printed page and images

No chunk above the reranker threshold, or the model finds no answer in them -> "not found", nothing invented.

Needs:  DATABASE_URL and OPENAI_API_KEY (environment or .env), as for index.py / search.py
Usage:  python answer.py "what is the wheel nut torque" [--doc tata] [--top 5] [--model gpt-6.2-sol]
In code:
    a = Answerer(doc="tata")                      # loads search once; reuse for every question
    r = a.ask("what is the wheel nut torque")
    r["answer"], r["citations"]
"""
import argparse
import os
import re

from index import load_env
from search import THRESHOLD, Searcher

MODEL = os.environ.get("ANSWER_MODEL", "gpt-6-luna")
NOT_FOUND = "NOT_FOUND"

INSTRUCTIONS = f"""You answer questions about technical documents using ONLY the numbered sources given.
Rules:
- Use only facts stated in the sources. Do not add knowledge of your own.
- If the sources do not answer the question, reply with exactly: {NOT_FOUND}
- After every fact, cite the source number(s) in square brackets, e.g. [2] or [1][3].
- Copy values, units, part numbers and limits exactly as written in the sources.
- If sources give different values (e.g. for different models or conditions), give each with its condition and citation.
- Be concise: a direct answer first, then any needed conditions or steps."""


class Answerer:
    def __init__(self, doc=None, model=MODEL):
        load_env()
        from openai import OpenAI
        self.client, self.model = OpenAI(), model
        self.searcher = Searcher(doc)

    def ask(self, question, top=5, threshold=THRESHOLD):
        hits = self.searcher.search(question, top=top, threshold=threshold)
        result = dict(question=question, model=self.model, found=False, citations=[], hits=hits,
                      answer="Not found in the documents.")
        if not hits:
            return result
        sources = "\n\n".join(f"[{n}] {h['context']}\n{h['body']}" for n, h in enumerate(hits, 1))
        res = self.client.responses.create(model=self.model, instructions=INSTRUCTIONS,
                                           input=f"Sources:\n\n{sources}\n\nQuestion: {question}")
        text = res.output_text.strip()
        if not text or text == NOT_FOUND:
            return result
        cited = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)))
        result.update(found=True, answer=text, citations=[dict(
            n=n, chunk_id=hits[n - 1]["id"], doc=hits[n - 1]["doc"],
            section=" > ".join(hits[n - 1]["section_path"] or []),
            heading=hits[n - 1]["heading"], printed_pages=hits[n - 1]["printed_pages"],
            pdf_pages=hits[n - 1]["pdf_pages"], images=hits[n - 1]["images"]) for n in cited])
        return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--doc", help="answer from one document (its folder name, e.g. tata); default: all")
    ap.add_argument("--top", type=int, default=5, help="chunks given to the model")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="minimum reranker score 0-1")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    r = Answerer(a.doc, a.model).ask(a.question, a.top, a.threshold)
    print("\n" + r["answer"])
    if r["citations"]:
        print("\nSources:")
        for c in r["citations"]:
            pages = "p. " + ", ".join(c["printed_pages"]) if c["printed_pages"] else ""
            print(f"  [{c['n']}] {c['doc']} > {c['section']}"
                  + (f" > {c['heading']}" if c["heading"] and c["heading"] not in c["section"] else "")
                  + f" | {pages} (pdf page {', '.join(map(str, c['pdf_pages']))})")
            if c["images"]:
                print("      images:", ", ".join(c["images"]))


if __name__ == "__main__":
    main()