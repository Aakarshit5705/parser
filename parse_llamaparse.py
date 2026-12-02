"""
LlamaParse parser test for the hybrid RAG pipeline (llama-cloud SDK v2).

Writes, per PDF:
  <out>/<pdf_name>/document.md    - full markdown (page headers/footers removed)
  <out>/<pdf_name>/summary.json   - timing, credits, heading counts

Install:
  pip install "llama-cloud>=1.0"
  export LLAMA_CLOUD_API_KEY=llx-...        # from cloud.llamaindex.ai

Run:
  python parse_llamaparse.py sample_policy_and_procedures_manual.pdf sample-privacy-policy-template.pdf
  python parse_llamaparse.py my.pdf --tier agentic      # tiers: fast, cost_effective, agentic, agentic_plus

Note: the PDF is uploaded to LlamaIndex's cloud. Use only sample / non-confidential files.
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from llama_cloud import LlamaCloud


def run(client: LlamaCloud, pdf: Path, out_root: Path, tier: str):
    out_dir = out_root / pdf.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with open(pdf, "rb") as f:
        result = client.parsing.parse(
            tier=tier,
            version="latest",
            upload_file=(pdf.name, f, "application/pdf"),
            output_options={"markdown": {"tables": {"merge_continued_tables": True}}},
            expand=["markdown", "usage"],
        )
    secs = time.perf_counter() - t0

    # Page markdown comes without the page header/footer (those are returned separately)
    pages, failed = [], []
    for p in result.markdown.pages:
        if getattr(p, "success", False):
            pages.append(f"<!-- page {p.page_number} -->\n{p.markdown}")
        else:
            failed.append({"page": p.page_number, "error": getattr(p, "error", "")})
    md = "\n\n".join(pages)

    (out_dir / "document.md").write_text(md, encoding="utf-8")

    headings = [l for l in md.splitlines() if re.match(r"^#{1,6} ", l)]
    levels = Counter(len(h.split(" ", 1)[0]) for h in headings)
    usage = result.job.usage
    summary = {
        "pdf": pdf.name,
        "parser": f"llamaparse-{tier}",
        "pages": len(result.markdown.pages),
        "failed_pages": failed,
        "seconds": round(secs, 2),
        "sec_per_page": round(secs / max(len(result.markdown.pages), 1), 3),
        "credits": usage.credits if usage else None,
        "headings": len(headings),
        "heading_levels": {f"h{k}": v for k, v in sorted(levels.items())},
        "tables": len(re.findall(r"^\|[-| :]+\|\s*$", md, flags=re.M)),
        "job_id": result.job.id,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== {pdf.name}")
    print(json.dumps(summary, indent=2))
    print("First 25 headings:")
    for h in headings[:25]:
        print("  " + h.strip())
    print(f"Output: {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("parsed_llamaparse"))
    ap.add_argument("--tier", default="cost_effective",
                    choices=["fast", "cost_effective", "agentic", "agentic_plus"])
    args = ap.parse_args()

    api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise SystemExit("Set LLAMA_CLOUD_API_KEY first.")
    client = LlamaCloud(api_key=api_key)

    for pdf in args.pdfs:
        run(client, pdf, args.out, args.tier)


if __name__ == "__main__":
    main()