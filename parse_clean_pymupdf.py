"""
Parse a manual-style PDF with PyMuPDF4LLM (+Layout) and fix the known parse issues.

Fixes applied (no LLM needed):
  1. Section per page      -> read from the running header (e.g. "2.4  Switches, gauges & indicators | Know Your Vehicle")
                              and validated against the CONTENTS pages. Pages without a header inherit the previous section.
  2. Printed page numbers  -> read from the page footer ("43", "iii"); citations use these, not the PDF index.
  3. Running header lines  -> removed from the page markdown (they live in metadata now).
  4. TOC tables            -> removed (rows with dotted leaders "......  43").
  5. Blank forms           -> tables that are >85% empty are removed (service-record pages).
  6. Junk images           -> images smaller than --min-img px (icons, logos) are removed.
  7. Stray page numbers    -> lines / picture-text that only contain a page number are removed.

Problems that need the page image to fix (flagged, and optionally fixed with --llm-fix):
  - reading_order : numbered list goes backwards (e.g. 24 after 30) or paragraphs start mid-sentence
  - orphan_values : value lines detached from their labels (e.g. "10 mkg 45 to 50 mkg 12 mkg")
  With --llm-fix, flagged pages are re-transcribed by a vision LLM from the page image.

Install:
  pip install pymupdf4llm pymupdf-layout
  pip install openai                      # only for --llm-fix
  export OPENAI_API_KEY=sk-...            # only for --llm-fix

Run:
  python parse_clean_pymupdf.py manual.pdf
  python parse_clean_pymupdf.py manual.pdf --llm-fix
  python parse_clean_pymupdf.py manual.pdf --pages 135-147        # quick test on a page range

Output (in <out>/<pdf_name>/):
  pages.jsonl     one record per page: pdf_page, printed_page, chapter, section_no, section_title, flags, markdown
  document.md     cleaned markdown with <!-- page --> markers (for reading)
  report.json     counts, flagged pages, what was removed
  images/         kept images
"""

import argparse
import base64
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import pymupdf
import pymupdf4llm

HEADER_BAND = 0.09   # top 9% of page = running header
FOOTER_BAND = 0.08   # bottom 8% of page = page number

ROMAN = re.compile(r"^(?=[ivxlc]+$)c{0,3}(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$", re.I)
SEC_RE = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+(.+?)\s*$")
TOC_LINE = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+(.+?)\s*\.{3,}\s*(\d{1,3})\s*$")
CHAP_LINE = re.compile(r"^\s*(\d{1,2})\.\s+([A-Za-z][^.\d]{2,60})$")
DOTS = re.compile(r"\.{5,}")
LOWER_START = re.compile(r"^\s*(?:[-*]\s+)?[a-z]{2,}\b")
ROMAN_ITEM = re.compile(r"^\s*(?:[-*]\s+)?(?:[ivx]+[.)]|[a-z][.)])\s")
UNITS = {"mkg", "nm", "mm", "cm", "kg", "gm", "bar", "psi", "kmph", "km", "rpm", "litres", "litre",
         "l", "v", "w", "a", "ah", "kw", "cc", "%", "sq", "mkg.", "to", "-", "x"}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# ---------------------------------------------------------------- TOC

def parse_toc(doc, max_pages=12):
    """Read section numbers/titles from the CONTENTS pages: {'2.3': 'Instrument panel', ...}.
    Handles both 'n.n Title ..... 43' on one line and the number on its own line."""
    sections, chapters = {}, {}
    for i in range(min(max_pages, doc.page_count)):
        lines = [l.strip() for l in doc[i].get_text().splitlines() if l.strip()]
        joined = []
        k = 0
        while k < len(lines):
            l = lines[k]
            if re.fullmatch(r"\d{1,2}\.\d{1,2}|\d{1,2}\.", l) and k + 1 < len(lines):
                joined.append(f"{l} {lines[k + 1]}")
                k += 2
            else:
                joined.append(l)
                k += 1
        page_secs = {}
        for line in joined:
            m = TOC_LINE.match(line)
            if m:
                page_secs[m.group(1)] = re.sub(r"\s+", " ", m.group(2)).strip(" .")
                continue
            c = CHAP_LINE.match(line)
            if c:
                chapters[c.group(1)] = c.group(2).strip()
        if len(page_secs) >= 3:          # a real contents page
            sections.update(page_secs)
        elif sections:                   # contents pages are over
            break
    return sections, chapters


# ---------------------------------------------------------------- header / footer

def read_header(page, toc_sections):
    """Return (section_no, section_title, chapter_label, header_lines) from the top band."""
    r = page.rect
    band = page.get_text("text", clip=pymupdf.Rect(0, 0, r.width, r.height * HEADER_BAND))
    lines = [l.strip() for l in band.splitlines() if l.strip()]
    sec_no = sec_title = chapter_label = None
    for i, l in enumerate(lines):
        m = SEC_RE.match(l)
        if m and m.group(1) in toc_sections:
            sec_no = m.group(1)
            sec_title = toc_sections[sec_no]
            rest = [x for x in lines[i + 1:i + 2] if not SEC_RE.match(x)]
            chapter_label = rest[0] if rest else None
            break
    return sec_no, sec_title, chapter_label, lines


def page_number_candidates(page):
    """Numbers / roman numerals in the footer band (tables can also reach into it, so keep all)."""
    r = page.rect
    band = page.get_text("text", clip=pymupdf.Rect(0, r.height * (1 - FOOTER_BAND), r.width, r.height))
    return [t.lower() for t in band.split() if (t.isdigit() and len(t) <= 3) or ROMAN.match(t)]


def resolve_page_numbers(cands):
    """cands: {pdf_page: [tokens]}. Pick the token that keeps printed = pdf_page + offset consistent with
    neighbouring pages; infer the number when the footer has none (e.g. rotated table pages)."""
    out, offset = {}, None
    for pno in sorted(cands):
        nums = [int(t) for t in cands[pno] if t.isdigit()]
        roman = [t for t in cands[pno] if not t.isdigit()]
        pick = None
        if offset is not None and (pno + offset) in nums:
            pick = pno + offset
        elif len(nums) == 1 and (offset is None or abs(nums[0] - pno - offset) <= 8):
            pick = nums[0]
        if pick is not None:
            offset = pick - pno
            out[pno] = (str(pick), False)
        elif roman and offset is None:                 # roman numerals only in the front matter
            out[pno] = (roman[-1], False)
        elif offset is not None:
            out[pno] = (str(pno + offset), True)      # inferred
        else:
            out[pno] = (None, False)
    return out


# ---------------------------------------------------------------- markdown cleaning

def strip_header_lines(md, sec_no, sec_title, chapter_labels):
    out = []
    targets = set()
    if sec_no:
        targets.add(norm(f"{sec_no} {sec_title}"))
    targets |= {norm(c) for c in chapter_labels if c}
    for line in md.splitlines():
        bare = norm(re.sub(r"^#+\s*", "", line))
        if bare and (bare in targets or (sec_no and bare.startswith(norm(sec_no)) and norm(sec_title) in bare
                                         and len(bare) <= len(norm(f"{sec_no} {sec_title}")) + 40)):
            continue
        out.append(line)
    return "\n".join(out)


def split_tables(md):
    """Yield ('table', lines) / ('text', lines) blocks."""
    block, kind = [], None
    for line in md.splitlines():
        k = "table" if line.lstrip().startswith("|") else "text"
        if k != kind and block:
            yield kind, block
            block = []
        kind = k
        block.append(line)
    if block:
        yield kind, block


def table_cells(lines):
    cells = []
    for l in lines:
        if re.match(r"^\s*\|[\s\-:|]+\|\s*$", l):
            continue
        cells += [c.strip() for c in l.strip().strip("|").split("|")]
    return cells


def clean_tables(md, removed):
    out = []
    for kind, lines in split_tables(md):
        if kind == "table":
            dotted = sum(1 for l in lines if DOTS.search(l))
            if dotted >= 3:
                removed["toc_tables"] += 1
                continue
            cells = table_cells(lines)
            if cells and sum(1 for c in cells if not re.sub(r"<br>", "", c).strip()) / len(cells) > 0.85:
                removed["blank_form_tables"] += 1
                continue
        out += lines
    return "\n".join(out)


def clean_images(md, min_px, removed):
    def keep(m):
        path = m.group(1)
        try:
            pix = pymupdf.Pixmap(path)
            if pix.width < min_px or pix.height < min_px:
                os.remove(path)
                removed["small_images"] += 1
                return ""
        except Exception:
            pass
        return m.group(0)
    return re.sub(r"!\[\]\(([^)]+)\)", keep, md)


def clean_misc(md, printed_page, removed):
    # picture-text blocks that only hold a page number / nothing useful
    def pic(m):
        inner = re.sub(r"<br>", " ", m.group(1)).strip()
        if not inner or (printed_page and inner == printed_page) or re.fullmatch(r"\d{1,3}", inner):
            removed["junk_picture_text"] += 1
            return ""
        return m.group(0)
    md = re.sub(r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", pic, md, flags=re.S)
    lines = []
    for line in md.splitlines():
        if re.fullmatch(r"\s*\d{1,3}\s*", line) and (printed_page is None or line.strip() == printed_page):
            removed["stray_page_numbers"] += 1
            continue
        # sentence split across a column/page break: "If there is a malfunction" + "the system turns off..."
        if LOWER_START.match(line) and not ROMAN_ITEM.match(line):
            j = len(lines) - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            prev = lines[j].rstrip() if j >= 0 else ""
            if prev and not prev.lstrip().startswith(("|", "#", "!", "<")) and not re.search(r"[.:;!?)\]]\**$", prev):
                lines[j] = prev + " " + re.sub(r"^\s*(?:[-*]\s+)?", "", line)
                del lines[j + 1:]
                removed["merged_split_sentences"] += 1
                continue
        lines.append(line)
    md = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", md).strip()


# ---------------------------------------------------------------- problem detection

def detect_flags(md):
    flags = []
    text_lines = [l for k, ls in split_tables(md) if k == "text" for l in ls]

    # numbered list going backwards (not a restart at 1)
    nums = []
    for l in text_lines:
        m = re.match(r"^\s*(?:[-*]\s*)?(\d{1,2})\.\s+\S", l)
        if m:
            nums.append(int(m.group(1)))
    backwards = sum(1 for a, b in zip(nums, nums[1:]) if b < a and b != 1)
    # fragments starting mid-sentence that could NOT be merged (previous line ended a sentence) = misplaced text
    # (the page's first line is skipped: it usually just continues the previous page)
    body = [l for l in text_lines if l.strip()][1:]
    midsentence = sum(1 for l in body if LOWER_START.match(l) and not ROMAN_ITEM.match(l))
    if backwards >= 1 or midsentence >= 1:
        flags.append("reading_order")

    # value lines detached from labels: mostly numbers/units, outside tables
    orphan = 0
    for l in text_lines:
        toks = re.sub(r"[*,;:()]", " ", l).split()
        if len(toks) >= 2:
            numeric = sum(1 for t in toks if re.fullmatch(r"[\d.\-±/]+", t) or t.lower() in UNITS)
            if numeric / len(toks) >= 0.7:
                orphan += 1
    if orphan >= 2:
        flags.append("orphan_values")
    return flags


# ---------------------------------------------------------------- vision LLM fix

LLM_PROMPT = """You are fixing a PDF-to-markdown conversion of ONE page of a vehicle service manual.
You get the page image and the current markdown, which has errors: wrong reading order and/or table values detached from their labels.

Return corrected markdown for this page only:
- Follow the page image for reading order, step order and table structure.
- Rebuild tables as markdown tables so every value sits next to its label; keep units exactly as printed.
- Keep every image line of the form ![](...) exactly as written, next to its caption.
- Keep existing <!-- Start of picture text --> ... <!-- End of picture text --> blocks as they are. Never create new ones and never put body text inside them.
- Do NOT include the running header (section title / chapter name at the top) or the page number.
- Do NOT add, explain or summarise anything that is not printed on the page.
Return only the markdown."""


def llm_fix_page(client, model, page, md):
    png = page.get_pixmap(dpi=150).tobytes("png")
    b64 = base64.b64encode(png).decode()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": LLM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": f"Current markdown:\n\n{md}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]},
        ],
        **({"temperature": 0} if model.startswith("gpt-4") else {}),
    )
    out = resp.choices[0].message.content.strip()
    return re.sub(r"^```(?:markdown)?\s*|\s*```$", "", out)


PIC_TEXT = re.compile(r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", re.S)
IMG_LINK = re.compile(r"!\[\]\([^)]+\)")


def post_llm_cleanup(old_md, new_md, sec_no, sec_title, chapter_labels):
    """Guard rails on the LLM output:
    - drop the running header if the LLM put it back (e.g. '## 5.4 Tightening torques  Technical Information')
    - drop picture-text blocks the LLM invented (only blocks that existed before are allowed)
    - re-attach any image link the LLM dropped"""
    md = strip_header_lines(new_md, sec_no, sec_title, chapter_labels)

    allowed = {norm(b) for b in PIC_TEXT.findall(old_md)}
    md = PIC_TEXT.sub(lambda m: m.group(0) if norm(m.group(1)) in allowed else "", md)

    missing = [l for l in IMG_LINK.findall(old_md) if l not in md]
    if missing:
        md = md.rstrip() + "\n\n" + "\n\n".join(missing)
    return re.sub(r"\n{3,}", "\n\n", md).strip()


# ---------------------------------------------------------------- main

def parse_range(spec, n):
    if not spec:
        return list(range(n))
    pages = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        pages += list(range(int(a) - 1, int(b or a)))
    return [p for p in pages if 0 <= p < n]


def run(pdf, out_root, pages_spec, min_img, llm_fix, model):
    out_dir = out_root / pdf.stem
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)

    toc_sections, toc_chapters = parse_toc(doc)
    print(f"TOC: {len(toc_sections)} sections, {len(toc_chapters)} chapters")

    page_ids = parse_range(pages_spec, doc.page_count)

    # headers + footers are read BEFORE conversion: to_markdown changes rotated pages in place
    headers, num_cands = {}, {}
    for i in page_ids:
        headers[i + 1] = read_header(doc[i], toc_sections)
        num_cands[i + 1] = page_number_candidates(doc[i])
    printed_numbers = resolve_page_numbers(num_cands)
    chapter_labels = {h[2] for h in headers.values() if h[2]}

    t0 = time.perf_counter()
    chunks = pymupdf4llm.to_markdown(pymupdf.open(pdf), pages=page_ids, page_chunks=True, header=False,
                                     footer=False, write_images=True, image_path=str(img_dir), use_ocr=False)
    parse_secs = time.perf_counter() - t0

    client = None
    if llm_fix:
        from openai import OpenAI
        client = OpenAI()

    removed = Counter()
    records, current = [], (None, None, None)
    for c in chunks:
        pno = c["metadata"]["page_number"]
        page = doc[pno - 1]
        sec_no, sec_title, chap_label, _ = headers[pno]
        if sec_no:
            current = (sec_no, sec_title, chap_label)
        sec_no, sec_title, chap_label = current
        chapter_no = sec_no.split(".")[0] if sec_no else None
        printed, printed_inferred = printed_numbers[pno]

        md = c["text"]
        md = strip_header_lines(md, sec_no, sec_title, chapter_labels)
        md = clean_tables(md, removed)
        md = clean_images(md, min_img, removed)
        md = clean_misc(md, printed, removed)
        flags = detect_flags(md) if md else []

        fixed = False
        if client and flags:
            try:
                new_md = llm_fix_page(client, model, page, md)
                md = post_llm_cleanup(md, new_md, sec_no, sec_title, chapter_labels)
                fixed = True
            except Exception as e:
                print(f"  LLM fix failed on PDF page {pno}: {e}")

        records.append({
            "pdf_page": pno,
            "printed_page": printed,
            "printed_page_inferred": printed_inferred,
            "chapter_no": chapter_no,
            "chapter": toc_chapters.get(chapter_no) if chapter_no else None,
            "chapter_label": chap_label,
            "section_no": sec_no,
            "section_title": sec_title,
            "flags": flags,
            "llm_fixed": fixed,
            "empty": not md,
            "markdown": md,
        })

    with open(out_dir / "pages.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(out_dir / "document.md", "w", encoding="utf-8") as f:
        for r in records:
            if r["empty"]:
                continue
            f.write(f"\n<!-- pdf_page={r['pdf_page']} printed_page={r['printed_page']} "
                    f"section={r['section_no']} {r['section_title']} flags={','.join(r['flags']) or '-'} -->\n")
            f.write(r["markdown"] + "\n")

    flagged = [{"pdf_page": r["pdf_page"], "printed_page": r["printed_page"], "section": r["section_no"],
                "flags": r["flags"], "llm_fixed": r["llm_fixed"]} for r in records if r["flags"]]
    report = {
        "pdf": pdf.name,
        "pages_parsed": len(records),
        "parse_seconds": round(parse_secs, 1),
        "toc_sections": len(toc_sections),
        "sections_found_in_headers": sorted({h[0] for h in headers.values() if h[0]},
                                            key=lambda s: [int(x) for x in s.split(".")]),
        "sections_missing": sorted(set(toc_sections) - {h[0] for h in headers.values() if h[0]},
                                   key=lambda s: [int(x) for x in s.split(".")]),
        "pages_without_section": [r["pdf_page"] for r in records if not r["section_no"]],
        "pages_without_printed_number": [r["pdf_page"] for r in records if not r["printed_page"]],
        "empty_pages_after_cleaning": [r["pdf_page"] for r in records if r["empty"]],
        "removed": dict(removed),
        "flagged_pages": flagged,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k != "flagged_pages"}, indent=2))
    print(f"Flagged pages ({len(flagged)}):")
    for fp in flagged:
        print(f"  pdf {fp['pdf_page']:>3}  p.{fp['printed_page']}  sec {fp['section']}  {fp['flags']}"
              f"{'  -> fixed by LLM' if fp['llm_fixed'] else ''}")
    print(f"Output: {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=Path("parsed_clean"))
    ap.add_argument("--pages", help="1-based PDF pages, e.g. '135-147' or '45,62,103'")
    ap.add_argument("--min-img", type=int, default=60, help="drop images smaller than this (px) on either side")
    ap.add_argument("--llm-fix", action="store_true", help="re-transcribe flagged pages with a vision LLM")
    ap.add_argument("--model", default=os.environ.get("FIX_MODEL", "gpt-4.1-mini"))
    args = ap.parse_args()
    pymupdf4llm.use_layout(True)
    run(args.pdf, args.out, args.pages, args.min_img, args.llm_fix, args.model)


if __name__ == "__main__":
    main()