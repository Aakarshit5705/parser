"""
Structure-aware chunker:  parsed/<parser>/<name>/pages.jsonl  ->  chunks.jsonl (same folder)

Uses only the structure the parser already wrote - no document-specific rules:
  * section_path / sections_on_page of every page   -> chunks never cross a section
  * markdown headings (#), tables (|), images (![..]), picture text blocks
  * text is packed paragraph by paragraph up to a token budget; a heading starts a new chunk
  * tables get their own chunks; long tables are split by rows with the header row repeated
  * every chunk starts with a context line:  <title> > <section path> > <heading> | p. <pages>

Usage:  python chunk.py parsed/docling/tata [--title "Tata LP/LPT 613 Service Book"] [--max-tokens 512]
"""
import argparse
import json
import re
from pathlib import Path

TARGET = 400       
MIN_CHUNK = 60      
MIN_BEFORE_HEADING = 80   

def tokens(s):
    """Rough token count (words + punctuation); close to BERT-style tokenizers for this kind of text."""
    return len(re.findall(r"\w+|[^\w\s]", s))


def norm(s):
    """Compare headings with section titles: no '#', no leading numbering, letters/digits only."""
    s = re.sub(r"^[#\s]*[\d.]*\s*", "", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def blocks(md):
    """Page markdown -> (kind, text, image_path) blocks. Blocks are separated by blank lines."""
    out, caption = [], None
    for b in re.split(r"\n\s*\n", md.strip()):
        b = b.strip()
        if not b:
            continue
        if b.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", b)
            caption = m.group(1).strip() if m else ""
            out.append(("image", f"[Image: {caption}]" if caption else "[Image]", m.group(2) if m else None))
        elif b.startswith("<!-- Start of picture text"):
            items = re.sub(r"<!--.*?-->", "", b, flags=re.S).split("<br>")
            items = [t.strip() for t in items if len(t.strip()) > 1 and re.search(r"[A-Za-z]", t)]  # drop lone labels
            if items:
                out.append(("text", "Image text: " + "; ".join(items), None))
        elif b.startswith("|"):
            out.append(("table", b, None))
        elif b.startswith("#"):
            out.append(("heading", b, None))
        elif caption is not None and b.strip("*_ ") == caption:
            continue                                        # caption already given with the image
        else:
            out.append(("text", b, None))
    return out


def split_text(text, budget):
    """A block longer than the budget -> pieces at sentence ends."""
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?;])\s+|<br>", text):
        if cur and tokens(cur + " " + s) > budget:
            parts.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    return parts + ([cur] if cur else [])


def split_table(table, budget):
    """Table rows -> pieces within the budget, each starting with the header row."""
    lines = table.splitlines()
    head = lines[:2] if len(lines) > 1 and set(lines[1]) <= set("|-: ") else []
    rows, parts, cur = lines[len(head):], [], []
    first = lambda r: r.strip().strip("|").split("|")[0].strip()
    numbered = lambda r: re.fullmatch(r"\d{1,3}[.)]?(\s.*)?", first(r)) is not None
    if head and numbered(head[0]) and sum(map(numbered, rows)) >= len(rows) / 2:
        repeat, cur = [], list(head)    # no real header
    else:
        repeat = head                   # real header:
    for r in rows:
        if cur and tokens("\n".join(repeat + cur + [r])) > budget:
            parts.append("\n".join(repeat + cur))
            cur = []
        cur.append(r)
    return parts + (["\n".join(repeat + cur)] if cur else [])


def chunk_document(folder, title, max_tokens):
    pages = [json.loads(l) for l in open(Path(folder) / "pages.jsonl", encoding="utf-8")]

    # 1. every block with its page and section; a section starting mid-page starts at its heading
    items, path = [], []
    for p in pages:
        starts = {norm(t): t for t in p.get("sections_on_page") or []}
        page_path = p.get("section_path") or path
        if not any(k == "heading" and norm(t) in starts for k, t, _ in blocks(p["markdown"])):
            path = page_path                                # no heading to switch at: whole page
        for kind, text, img in blocks(p["markdown"]):
            if kind == "heading" and norm(text) in starts:  # a section starts here
                levels = [norm(t) for t in page_path]
                k = norm(text)
                path = page_path[:levels.index(k) + 1] if k in levels else page_path[:-1] + [starts[k]]
            items.append(dict(kind=kind, text=text, img=img, page=p["pdf_page"],
                              printed=p.get("printed_page"), path=tuple(path)))

    # 2. pack blocks into chunks, never across a section
    chunks = []

    def emit(parts, heading):
        body = [x for x in parts if x["kind"] != "heading" or len(parts) > 1]
        if not body or all(x["kind"] == "heading" for x in body):
            return                                          # heading alone: already in the context line
        chunks.append(dict(parts=body, heading=body[0].get("under", heading)))

    cur, heading, section, after_table = [], None, None, False
    for it in items:
        if it["path"] != section:
            emit(cur, heading)
            cur, heading, section = [], None, it["path"]
        size = sum(tokens(x["text"]) for x in cur)
        if it["kind"] == "heading":
            if any(x["kind"] != "heading" for x in cur) and (size >= MIN_BEFORE_HEADING or after_table):
                emit(cur, heading)                          # (text left after a table: its footnote)
                cur = []
            after_table = False
            heading = it["text"].lstrip("# ").strip()
            cur.append(dict(it, under=heading))
        elif it["kind"] == "table":
            it = dict(it, under=heading)
            lead = cur if size <= 60 else []                # a short intro/heading stays with its table
            if not lead:
                emit(cur, heading)
            cur = []
            for k, piece in enumerate(split_table(it["text"], TARGET)):
                parts = (lead if k == 0 else []) + [dict(it, text=piece, kind="table")]
                chunks.append(dict(parts=parts, heading=parts[0]["under"]))
            after_table = True
        else:
            it = dict(it, under=heading)
            if cur and size + tokens(it["text"]) > TARGET and any(x["kind"] != "heading" for x in cur):
                emit(cur, heading)
                cur = []
            for piece in split_text(it["text"], TARGET) if tokens(it["text"]) > TARGET else [it["text"]]:
                if cur and sum(tokens(x["text"]) for x in cur) + tokens(piece) > TARGET:
                    emit(cur, heading)
                    cur = []
                cur.append(dict(it, text=piece))
    emit(cur, heading)

    # small leftovers (a table footnote, the last sentence of a section) join the chunk before them
    merged = []
    for c in chunks:
        size = sum(tokens(x["text"]) for x in c["parts"])
        prev = merged[-1] if merged else None
        if (prev and size < MIN_CHUNK and c["parts"][0]["kind"] != "heading"
                and prev["parts"][0]["path"] == c["parts"][0]["path"]
                and sum(tokens(x["text"]) for x in prev["parts"]) + size <= max_tokens - 60):
            prev["parts"] = prev["parts"] + c["parts"]
        else:
            merged.append(c)
    chunks = merged

    # 3. records: context line + body, metadata for citations and neighbour lookup
    doc = Path(folder).name
    records = []
    for n, c in enumerate(chunks):
        parts = c["parts"]
        pdf_pages = sorted({x["page"] for x in parts})
        printed = list(dict.fromkeys(str(x["printed"]) for x in parts if x["printed"] is not None))
        path = list(parts[0]["path"])
        crumbs = [title] + path + ([c["heading"]] if c["heading"] and norm(c["heading"]) not in map(norm, path) else [])
        where = "p. " + "-".join(dict.fromkeys([printed[0], printed[-1]])) if printed else \
                "pdf p. " + "-".join(dict.fromkeys(map(str, [pdf_pages[0], pdf_pages[-1]])))
        context = " > ".join(crumbs) + " | " + where
        body = "\n\n".join(x["text"] for x in parts)
        kinds = {x["kind"] for x in parts} - {"heading"}
        records.append(dict(
            id=f"{doc}-{n:05d}", doc=doc, text=context + "\n\n" + body, body=body, context=context,
            section_path=path, heading=c["heading"], pdf_pages=pdf_pages, printed_pages=printed,
            type="table" if kinds == {"table"} else "text" if kinds <= {"text"} else "mixed",
            images=[x["img"] for x in parts if x["img"]], tokens=tokens(context + " " + body),
            prev_id=f"{doc}-{n - 1:05d}" if n else None, next_id=f"{doc}-{n + 1:05d}" if n < len(chunks) - 1 else None))
    over = [r["id"] for r in records if r["tokens"] > max_tokens]
    return records, over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="parser output folder holding pages.jsonl")
    ap.add_argument("--title", help="document title for the context line (default: folder name)")
    ap.add_argument("--max-tokens", type=int, default=512, help="embedding model limit to check against")
    a = ap.parse_args()
    records, over = chunk_document(a.folder, a.title or Path(a.folder).name, a.max_tokens)
    out = Path(a.folder) / "chunks.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sizes = sorted(r["tokens"] for r in records)
    print(f"{len(records)} chunks -> {out}")
    print(f"tokens: min {sizes[0]}  median {sizes[len(sizes) // 2]}  max {sizes[-1]}  "
          f"tables {sum(r['type'] == 'table' for r in records)}  with images {sum(bool(r['images']) for r in records)}")
    if over:
        print(f"over {a.max_tokens} tokens: {over}")


if __name__ == "__main__":
    main()