"""
PyMuPDF4LLM pipeline (no LLM anywhere).

Steps
  1. Metadata from the PDF: sections from CONTENTS + running header, printed page numbers.
  2. Parse every page with PyMuPDF4LLM in layout mode (images written to images/, linked in the markdown).
  3. Fix 1 - missing figures: diagrams drawn with vector lines (wiring diagrams, brake schematics, framed
     indicator symbols) that layout mode did not save are found with page.cluster_drawings(), rendered at
     150 dpi and linked in the markdown. Ruled tables / blank forms are skipped. A figure holding several
     framed pictures is split into one image per picture.
  4. Fix 2 - captions: every image gets the nearest 'caption' box (from the layout model) as its alt text:
     ![Fuel gauge](images/...). The image is placed right before its caption line. Images still without a
     caption take the short line right after them.
  5. Clean: running headers, TOC tables, blank service forms, tiny images, stray page numbers,
     sentences split across columns.
  6. Fix 3 - reading order: every page is also parsed in plain mode (PDF's own text order). The plain text is
     used when the page is flagged and plain has fewer problems, or when the page has no table and the two
     modes disagree on paragraph order (plain has no more problems and about the same text).
     Images + captions from layout mode are kept.
  7. Fix 4 - tables printed without lines (aligned columns, e.g. ignition key positions) are rebuilt as
     markdown tables from word positions on pages that have no table yet.
  8. Flag what is still suspicious: reading_order / orphan_values.

Install (same venv as before):
  pip install pymupdf4llm pymupdf-layout

Run:
  python run_pymupdf.py tata.pdf
  python run_pymupdf.py tata.pdf --pages 135-147      # quick test

Output: parsed/pymupdf/<pdf_name>/  pages.jsonl, document.md, report.json, images/
"""

import argparse
import bisect
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import pymupdf
import pymupdf4llm

# ================================================================ shared part (identical in run_pymupdf.py and run_docling.py)

IMG_DPI = 150        # both parsers save images at this resolution
HEADER_BAND = 0.09   # top 9% of page = running header
FOOTER_BAND = 0.08   # bottom 8% of page = page number

ROMAN = re.compile(r"^(?=[ivxlc]+$)c{0,3}(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$", re.I)
SEC_RE = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+(.+?)\s*$")
TOC_LINE = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+(.+?)\s*\.{3,}\s*(\d{1,3})\s*$")
CHAP_LINE = re.compile(r"^\s*(\d{1,2})\.\s+([A-Za-z][^.\d]{2,60})$")
DOTS = re.compile(r"\.{5,}")
LOWER_START = re.compile(r"^\s*(?:[-*]\s+)?[a-z]{2,}\b")
ROMAN_ITEM = re.compile(r"^\s*(?:[-*]\s+)?(?:[ivx]+[.)]|[a-z][.)])\s")
IMG_REF = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
PIC_TEXT = re.compile(r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", re.S)
UNITS = {"mkg", "nm", "mm", "cm", "kg", "gm", "bar", "psi", "kmph", "km", "rpm", "litres", "litre",
         "l", "v", "w", "a", "ah", "kw", "cc", "%", "sq", "mkg.", "to", "-", "x"}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def sec_key(s):
    return [int(x) for x in s.split(".")]


def parse_range(spec, n):
    """'135-147,150' -> 0-based page ids. Empty -> all pages."""
    if not spec:
        return list(range(n))
    pages = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        pages += list(range(int(a) - 1, int(b or a)))
    return sorted({p for p in pages if 0 <= p < n})


# ================================================================ metadata (same for both parsers)

def parse_toc(doc, max_pages=12):
    """Sections from the CONTENTS pages: {'2.3': 'Instrument panel', ...} and chapters {'2': 'Know Your Vehicle'}.
    Handles 'n.n Title ..... 43' on one line and the number on its own line."""
    sections, chapters = {}, {}
    for i in range(min(max_pages, doc.page_count)):
        lines = [l.strip() for l in doc[i].get_text().splitlines() if l.strip()]
        joined, k = [], 0
        while k < len(lines):
            if re.fullmatch(r"\d{1,2}\.\d{1,2}|\d{1,2}\.", lines[k]) and k + 1 < len(lines):
                joined.append(f"{lines[k]} {lines[k + 1]}")
                k += 2
            else:
                joined.append(lines[k])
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


def read_header(page, toc_sections):
    """(section_no, toc_title, chapter_label, header_title) from the top band of the page.
    header_title is the title as printed in the header (can differ slightly from the CONTENTS page)."""
    r = page.rect
    band = page.get_text("text", clip=pymupdf.Rect(0, 0, r.width, r.height * HEADER_BAND))
    lines = [l.strip() for l in band.splitlines() if l.strip()]
    for i, l in enumerate(lines):
        m = SEC_RE.match(l)
        if m and m.group(1) in toc_sections:
            rest = [x for x in lines[i + 1:i + 2] if not SEC_RE.match(x)]
            return m.group(1), toc_sections[m.group(1)], (rest[0] if rest else None), m.group(2).strip()
    return None, None, None, None


def page_number_candidates(page):
    r = page.rect
    band = page.get_text("text", clip=pymupdf.Rect(0, r.height * (1 - FOOTER_BAND), r.width, r.height))
    return [t.lower() for t in band.split() if (t.isdigit() and len(t) <= 3) or ROMAN.match(t)]


def resolve_page_numbers(cands):
    """Pick the footer number that keeps printed = pdf_page + offset consistent with neighbouring pages;
    infer it when the footer has none (e.g. rotated table pages)."""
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


def read_metadata(pdf, page_ids):
    """Must run BEFORE pymupdf4llm (it changes rotated pages in place) -> uses its own document."""
    doc = pymupdf.open(pdf)
    toc_sections, toc_chapters = parse_toc(doc)
    headers = {i + 1: read_header(doc[i], toc_sections) for i in page_ids}
    printed = resolve_page_numbers({i + 1: page_number_candidates(doc[i]) for i in page_ids})
    doc.close()
    return {
        "toc_sections": toc_sections,
        "toc_chapters": toc_chapters,
        "headers": headers,
        "printed": printed,
        "chapter_labels": {h[2] for h in headers.values() if h[2]},
    }


# ================================================================ cleaning (same for both parsers)

def strip_header_lines(md, sec_no, titles, chapter_labels):
    """Remove the running header ('2.4 Switches ... | Know Your Vehicle') if the parser kept it.
    titles = section title from CONTENTS + title as printed in this page's header."""
    titles = [norm(t) for t in titles if t]
    targets = {norm(c) for c in chapter_labels if c}
    if sec_no:
        targets |= {f"{norm(sec_no)} {t}" for t in titles}
    out = []
    for line in md.splitlines():
        bare = norm(re.sub(r"^#+\s*", "", line))
        if bare and (bare in targets or (sec_no and bare.startswith(norm(sec_no) + " ")
                                         and any(t in bare and len(bare) <= len(t) + 45 for t in titles))):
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


def table_rows(lines):
    rows = []
    for l in lines:
        if re.match(r"^\s*\|[\s\-:|]+\|\s*$", l):          # separator |---|---|
            continue
        rows.append([re.sub(r"<br\s*/?>", " ", c).strip() for c in l.strip().strip("|").split("|")])
    return rows


def is_blank_form(rows):
    """Service-record style forms: columns after the first two are (almost) all empty,
    or the table is only a 1-2 row header without any numbers."""
    if not rows:
        return True
    cells = [c for r in rows for c in r]
    if sum(1 for c in cells if not c) / len(cells) > 0.85:
        return True
    ncols = max(len(r) for r in rows)
    if ncols >= 4:
        filled = sum(1 for r in rows if any(c for c in r[2:]))
        if len(rows) >= 5 and filled / len(rows) <= 0.2:
            return True
        if len(rows) <= 2 and not any(re.search(r"\d", c) for c in cells):
            return True
    return False


def clean_tables(md, removed):
    out = []
    for kind, lines in split_tables(md):
        if kind == "table":
            if sum(1 for l in lines if DOTS.search(l)) >= 3:
                removed["toc_tables"] += 1
                continue
            if is_blank_form(table_rows(lines)):
                removed["blank_form_tables"] += 1
                continue
        out += lines
    return "\n".join(out)


def relink_images(md, out_dir):
    """Make image paths relative to document.md so the images show in any markdown viewer."""
    def fix(m):
        p = Path(m.group(2))
        if not p.is_absolute() and not p.exists():
            p = out_dir / p
        try:
            rel = os.path.relpath(p.resolve(), out_dir.resolve())
        except ValueError:
            rel = str(p)
        return f"![{m.group(1)}]({rel.replace(os.sep, '/')})"
    return IMG_REF.sub(fix, md)


def clean_images(md, out_dir, min_px, removed):
    """Drop tiny images (icons, logos, bullets) and delete their files. Paths must be relative to out_dir."""
    def keep(m):
        path = out_dir / m.group(2)
        if not path.exists():
            removed["missing_image_files"] += 1
            return ""
        try:
            pix = pymupdf.Pixmap(str(path))
            if pix.width < min_px or pix.height < min_px:
                path.unlink()
                removed["small_images"] += 1
                return ""
        except Exception:
            pass
        return m.group(0)
    return IMG_REF.sub(keep, md)


def merge_continuation(lines, line):
    """Join a line that starts mid-sentence to the unfinished line before it. The unfinished line may be up to
    3 lines back when a quote box / caption was dropped in between:
    "10. Do not reinforce chassis frame," / "Helping you ... is our business." / "springs or axles ..."
    -> "10. Do not reinforce chassis frame, springs or axles ..." and the lines in between move after it."""
    filled = [k for k in range(len(lines)) if lines[k].strip()][-3:]
    for j in reversed(filled):
        prev = lines[j].rstrip()
        if prev.lstrip().startswith(("|", "#", "!", "<")) or re.fullmatch(r"\*\*.*\*\*", prev.strip()):
            return False
        if not re.search(r"[.:;!?)\]]\**$", prev):
            between = [l for l in lines[j + 1:] if l.strip()]
            lines[j] = prev + " " + re.sub(r"^\s*(?:[-*]\s+)?", "", line).strip()
            del lines[j + 1:]
            for l in between:
                lines.extend(["", l])
            return True
    return False


def clean_misc(md, printed_page, removed):
    # picture-text blocks that only hold a page number / nothing
    def pic(m):
        inner = re.sub(r"<br>", " ", m.group(1)).strip()
        if not inner or (printed_page and inner == printed_page) or re.fullmatch(r"\d{1,3}", inner):
            removed["junk_picture_text"] += 1
            return ""
        return m.group(0)
    md = PIC_TEXT.sub(pic, md)

    lines = []
    for line in md.splitlines():
        # stray page number on its own line
        if re.fullmatch(r"\s*\d{1,3}\s*", line) and (printed_page is None or line.strip() == printed_page):
            removed["stray_page_numbers"] += 1
            continue
        # sentence split across a column/page break: "...ensure proper pressing of" + "rubber edge of blade..."
        if LOWER_START.match(line) and not ROMAN_ITEM.match(line) and merge_continuation(lines, line):
            removed["merged_split_sentences"] += 1
            continue
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def looks_like_caption(t):
    return (0 < len(t) <= 80 and len(t.split()) <= 12 and not t.startswith(("#", "|", "!", "<", "-", "*", "("))
            and not re.match(r"^\d{1,2}[.)]\s", t) and not re.search(r"[.:;,]$", t) and t[0].isupper())


def caption_fallback(md, removed):
    """Image without a caption -> use the short line right after it (skipping its picture-text block),
    e.g. ![](images/x.png) + 'Battery isolator switch' -> ![Battery isolator switch](images/x.png)."""
    lines = md.splitlines()
    for i, line in enumerate(lines):
        m = IMG_REF.fullmatch(line.strip())
        if not m or m.group(1).strip():
            continue
        j, in_pic = i + 1, False
        while j < len(lines):
            t = lines[j].strip()
            if t.startswith("<!-- Start of picture text"):
                in_pic = "End of picture text" not in t
            elif in_pic:
                in_pic = "End of picture text" not in t
            elif t:
                break
            j += 1
        if j < len(lines):
            cap = lines[j].strip().strip("_").strip()
            if looks_like_caption(cap):
                lines[i] = f"![{cap.replace('[', '(').replace(']', ')')}]({m.group(2)})"
                removed["captions_from_next_line"] += 1
    return "\n".join(lines)


def clean_page(md, out_dir, rec, chapter_labels, min_img, removed):
    """rec = page record from PageTracker.page_meta()"""
    printed = rec["printed_page"]
    md = strip_header_lines(md, rec["section_no"], [rec["section_title"], rec.get("_header_title")], chapter_labels)
    md = clean_tables(md, removed)
    md = relink_images(md, out_dir)
    md = clean_images(md, out_dir, min_img, removed)
    md = clean_misc(md, printed, removed)
    return caption_fallback(md, removed)


# ================================================================ problem flags (same for both parsers)

def problem_counts(md):
    """backwards     : numbered list going backwards (24 after 30, or '6)' before '2)'), not a restart at 1;
                    empty list items ('5.' with no text) also count here
    midsentence   : line starting mid-sentence after a finished sentence (page's first line skipped)
    orphan_lines  : lines outside tables that are only numbers/units (values cut off from their labels)"""
    text_lines = [l for k, ls in split_tables(md) if k == "text" for l in ls]
    nums = {".": [], ")": []}
    empty_items = 0
    for l in text_lines:
        if re.match(r"^\s*(?:[-*]\s*)?\d{1,2}[.)]\s*$", l):
            empty_items += 1
            continue
        m = re.match(r"^\s*(?:[-*]\s*)?(\d{1,2})([.)])\s+\S", l)
        if m:
            nums[m.group(2)].append(int(m.group(1)))
    backwards = empty_items + sum(1 for seq in nums.values() for a, b in zip(seq, seq[1:]) if b < a and b != 1)
    body = [l for l in text_lines if l.strip() and not IMG_REF.match(l.strip())]
    # a lowercase line right after a numbered item is that item's second sentence (pdf 149), not an error
    midsentence = sum(1 for prev, l in zip(body, body[1:])
                      if LOWER_START.match(l) and not ROMAN_ITEM.match(l)
                      and not re.match(r"^\s*(?:[-*]\s*)?\d{1,2}[.)]\s", prev))
    orphan = 0
    for l in text_lines:
        toks = re.sub(r"[*,;:()]", " ", l).split()
        if len(toks) >= 2:
            numeric = sum(1 for t in toks if re.fullmatch(r"[\d.\-±/]+", t) or t.lower() in UNITS)
            if numeric / len(toks) >= 0.7:
                orphan += 1
    return backwards, midsentence, orphan


def detect_flags(md):
    if not md:
        return []
    backwards, midsentence, orphan = problem_counts(md)
    flags = []
    if backwards or midsentence:
        flags.append("reading_order")
    if orphan >= 2:
        flags.append("orphan_values")
    return flags


def problem_score(md):
    """Lower is better. Numbering going backwards is the strongest sign of wrong order -> weight 2."""
    backwards, midsentence, orphan = problem_counts(md)
    return 2 * backwards + midsentence + (orphan if orphan >= 2 else 0)


# ================================================================ records + output (same for both parsers)

class PageTracker:
    """Pages without a running header inherit the previous page's section."""

    def __init__(self, meta):
        self.meta = meta
        self.current = (None, None, None)

    def page_meta(self, pno):
        sec_no, sec_title, chap_label, header_title = self.meta["headers"].get(pno, (None, None, None, None))
        if sec_no:
            self.current = (sec_no, sec_title, chap_label)
        sec_no, sec_title, chap_label = self.current
        printed, inferred = self.meta["printed"].get(pno, (None, False))
        chapter_no = sec_no.split(".")[0] if sec_no else None
        return {
            "pdf_page": pno,
            "printed_page": printed,
            "printed_page_inferred": inferred,
            "chapter_no": chapter_no,
            "chapter": self.meta["toc_chapters"].get(chapter_no) if chapter_no else None,
            "chapter_label": chap_label,
            "section_no": sec_no,
            "section_title": sec_title,
            "_header_title": header_title,     # internal, removed before writing
        }


def write_outputs(out_dir, parser_name, pdf, records, meta, parse_secs, removed, extra=None):
    for r in records:
        r.pop("_header_title", None)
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

    found = {h[0] for h in meta["headers"].values() if h[0]}
    all_md = "\n".join(r["markdown"] for r in records)
    flagged = [{"pdf_page": r["pdf_page"], "printed_page": r["printed_page"], "section": r["section_no"],
                "flags": r["flags"], "fix": r.get("fix")} for r in records if r["flags"] or r.get("fix")]
    report = {
        "parser": parser_name,
        "pdf": pdf.name,
        "pages_parsed": len(records),
        "parse_seconds": round(parse_secs, 1),
        "toc_sections": len(meta["toc_sections"]),
        "sections_found_in_headers": sorted(found, key=sec_key),
        "sections_missing": sorted(set(meta["toc_sections"]) - found, key=sec_key),
        "pages_without_section": [r["pdf_page"] for r in records if not r["section_no"]],
        "pages_without_printed_number": [r["pdf_page"] for r in records if not r["printed_page"]],
        "empty_pages_after_cleaning": [r["pdf_page"] for r in records if r["empty"]],
        "image_refs_in_md": len(IMG_REF.findall(all_md)),
        "tables_in_md": sum(1 for r in records for k, _ in split_tables(r["markdown"]) if k == "table"),
        "headings_in_md": sum(1 for l in all_md.splitlines() if re.match(r"^#{1,6}\s", l)),
        "removed": dict(removed),
        "pages_still_flagged": [r["pdf_page"] for r in records if r["flags"]],
        "flagged_or_fixed_pages": flagged,
        **(extra or {}),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k != "flagged_or_fixed_pages"}, indent=2))
    print(f"Flagged / fixed pages ({len(flagged)}):")
    for fp in flagged:
        print(f"  pdf {fp['pdf_page']:>3}  p.{fp['printed_page']}  sec {fp['section']}  "
              f"flags={fp['flags'] or '-'}  fix={fp['fix'] or '-'}")
    print(f"Output: {out_dir}")
    return report


# ================================================================ parser-specific part

FIG_MIN = 40          # vector figure must be at least 40 x 40 pt to be saved
CAPTION_GAP = 40      # caption must start within 40 pt below (or 20 pt above) the figure
IMG_NAME = re.compile(r"-(\d{4})-(\d{2})\.\w+$")   # pymupdf4llm image file name: <pdf>-<page>-<box index>.png


def page_no_of(chunk):
    md = chunk["metadata"]
    return md.get("page_number") or md.get("page")      # layout mode / plain mode use different keys


LIST_START = re.compile(r"^\s*(?:[-*•]\s|\d{1,2}[.)]\s|[a-z][.)]\s|[ivx]+[.)]\s)")
SPECIAL = ("|", "#", "!", "<", "```")


def unwrap(md):
    """Plain mode keeps the PDF's hard line wraps ('1. Wiper system components' / '(wiper motor, wheel box,' / ...).
    Join wrapped lines back into one line per paragraph / list item."""
    out = []
    for line in md.splitlines():
        s = line.strip()
        prev = out[-1].strip() if out else ""
        if (s and prev and not s.startswith(SPECIAL) and not prev.startswith(SPECIAL)
                and not LIST_START.match(s) and not re.fullmatch(r"\d{1,3}", s)
                and not re.fullmatch(r"\*\*.*\*\*", prev)):
            out[-1] = out[-1].rstrip() + " " + s
        else:
            out.append(line)
    return "\n".join(out)


def parse_layout(pdf, page_ids, img_dir):
    """Layout mode. Returns the document too (it is changed in place, e.g. rotated pages) so that
    page_boxes coordinates match when we render figures / read captions from it."""
    pymupdf4llm.use_layout(True)
    doc = pymupdf.open(pdf)
    chunks = pymupdf4llm.to_markdown(doc, pages=page_ids, page_chunks=True, header=False, footer=False,
                                     use_ocr=False, write_images=True, image_path=str(img_dir), dpi=IMG_DPI)
    return doc, {page_no_of(c): c for c in chunks}


def parse_plain(pdf, page_ids):
    """Plain mode: text in the PDF's own order (no layout model). Images are taken from layout mode."""
    pymupdf4llm.use_layout(False)
    with pymupdf.open(pdf) as doc:
        chunks = pymupdf4llm.to_markdown(doc, pages=page_ids, page_chunks=True, ignore_images=True)
    pymupdf4llm.use_layout(True)
    return {page_no_of(c): unwrap(c["text"]) for c in chunks}


# ---------------------------------------------------------------- fix 1 + 2: missing figures and captions

def overlap(a, b):
    r = pymupdf.Rect(a) & pymupdf.Rect(b)
    return 0.0 if r.is_empty else r.get_area()


def box_text(page, bbox):
    return re.sub(r"\s+", " ", page.get_textbox(pymupdf.Rect(bbox))).strip(" _*").replace("[", "(").replace("]", ")")


def find_caption(rect, captions, used):
    """Nearest 'caption' box (from the layout model) right below the figure, or just above it."""
    best = None
    for i, (cb, text) in enumerate(captions):
        if i in used or not text:
            continue
        c = pymupdf.Rect(cb)
        x_overlap = min(rect.x1, c.x1) - max(rect.x0, c.x0)
        if x_overlap < 0.3 * min(rect.width, c.width):
            continue
        below, above = c.y0 - rect.y1, rect.y0 - c.y1
        if -10 <= below <= CAPTION_GAP:
            gap = max(below, 0)
        elif -10 <= above <= CAPTION_GAP / 2:
            gap = max(above, 0) + 5
        else:
            continue
        if best is None or gap < best[0]:
            best = (gap, i)
    if best is None:
        return ""
    used.add(best[1])
    return captions[best[1]][1]


def is_grid(page, rect):
    """Only straight horizontal/vertical lines and boxes, no picture inside = a ruled table or blank form."""
    if any(overlap(rect, i["bbox"]) > 0 for i in page.get_image_info()):
        return False
    n = 0
    for d in page.get_drawings():
        if not overlap(rect, d["rect"]):
            continue
        for it in d["items"]:
            if it[0] == "l" and (abs(it[1].x - it[2].x) < 0.5 or abs(it[1].y - it[2].y) < 0.5):
                n += 1
            elif it[0] != "re":
                return False
    return n >= 8


def missing_figures(page, boxes):
    """Figures drawn with vector lines (wiring diagrams, schematics, framed indicator symbols) that the layout
    model did not save as a picture: clusters of drawings not covered by any picture/table box."""
    R = page.rect
    covered = [b["bbox"] for b in boxes if b["class"] in ("picture", "table")]
    texts = [b["bbox"] for b in boxes if b["class"] not in ("picture", "table", "page-header", "page-footer")]
    cands = []
    for r in page.cluster_drawings():
        r = pymupdf.Rect(r) & R
        if r.is_empty or r.width < FIG_MIN or r.height < FIG_MIN:
            continue
        if r.y1 < R.height * HEADER_BAND or r.y0 > R.height * (1 - FOOTER_BAND):
            continue
        a = r.get_area()
        if sum(overlap(r, c) for c in covered) / a > 0.25:      # already saved as picture / is a table
            continue
        if sum(overlap(r, t) for t in texts) / a > 0.5:         # a box drawn around text, not a figure
            continue
        if is_grid(page, r):                                    # ruled table / blank form
            continue
        cands.append(r)
    # nested figures: a frame holding ONE figure -> keep the frame; holding SEVERAL -> keep them separately
    keep = []
    for r in cands:
        inner = [c for c in cands if c is not r and overlap(c, r) / c.get_area() > 0.8 and c.get_area() < r.get_area()]
        outer = [c for c in cands if c is not r and overlap(r, c) / r.get_area() > 0.8 and c.get_area() > r.get_area()]
        if len(inner) >= 2:
            continue
        if outer and all(len([x for x in cands if x is not o and overlap(x, o) / x.get_area() > 0.8
                              and x.get_area() < o.get_area()]) < 2 for o in outer):
            continue
        keep.append(r)
    parts = [p for r in keep for p in split_figure(page, r)]
    return sorted(parts, key=lambda r: (r.y0, r.x0))


def split_figure(page, rect):
    """A figure holding several pictures in their own frames (pdf 47: SERV / GLOW / fog lamp symbols)
    -> one figure per framed picture."""
    imgs = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()
            if overlap(rect, i["bbox"]) / max(pymupdf.Rect(i["bbox"]).get_area(), 1) > 0.8]
    if len(imgs) < 2:
        return [rect]
    frames = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()
              if rect.contains(d["rect"]) and pymupdf.Rect(d["rect"]).get_area() < 0.9 * rect.get_area()]
    parts = []
    for im in imgs:
        around = [f for f in frames if f.contains(im)]
        part = min(around, key=lambda f: f.get_area()) if around else im
        if part.width >= FIG_MIN / 2 and part.height >= FIG_MIN / 2 and not any(part == p for p in parts):
            parts.append(part)
    return parts or [rect]


def insert_image(md, ref, caption):
    """Put the image right before its caption line if the caption is in the text, else at the end of the page."""
    if caption:
        lines = md.splitlines()
        hits = [i for i, line in enumerate(lines)
                if not line.lstrip().startswith(("#", "!", "|")) and norm(line) == norm(caption)]
        plain_hits = [i for i in hits if not lines[i].strip().startswith("**")]   # skip bold headings
        if hits:
            i = (plain_hits or hits)[0]
            lines[i:i] = [ref, ""]
            return "\n".join(lines)
    return (md.rstrip() + "\n\n" + ref).strip()


def add_figures_and_captions(md, page, chunk, img_dir, pdf_name, stats):
    boxes = chunk.get("page_boxes") or []
    by_index = {b["index"]: b for b in boxes}
    captions = [(b["bbox"], box_text(page, b["bbox"])) for b in boxes if b["class"] == "caption"]
    used = set()

    # fix 2: caption for images the layout model already saved
    def captioned(m):
        idx = IMG_NAME.search(m.group(2))
        box = by_index.get(int(idx.group(2))) if idx else None
        cap = find_caption(pymupdf.Rect(box["bbox"]), captions, used) if box else ""
        if cap:
            stats["captions_added"] += 1
        return f"![{cap}]({m.group(2)})" if cap else m.group(0)
    md = IMG_REF.sub(captioned, md)

    # fix 1: vector figures the layout model missed -> render that area of the page
    pno = page.number + 1
    for k, rect in enumerate(missing_figures(page, boxes), 1):
        path = img_dir / f"{pdf_name}-{pno:04d}-v{k:02d}.png"
        page.get_pixmap(clip=rect, dpi=IMG_DPI).save(str(path))
        cap = find_caption(rect, captions, used)
        md = insert_image(md, f"![{cap}]({path})", cap)
        stats["vector_figures_added"] += 1
        stats["captions_added"] += bool(cap)
    return md


# ---------------------------------------------------------------- fix 4: tables without ruling lines

CELL_GAP = 12      # pt: a wider gap between words starts a new cell
COL_TOL = 8        # pt: cells starting within this distance belong to the same column


def text_rows(page):
    """Words grouped into visual rows; each row split into cells at wide gaps."""
    rows = {}
    for w in page.get_text("words"):
        rows.setdefault(round(w[3] / 3), []).append(w)
    out = []
    for k in sorted(rows):
        ws = sorted(rows[k], key=lambda w: w[0])
        cells = []
        for w in ws:
            if cells and w[0] - cells[-1]["x1"] <= CELL_GAP:
                cells[-1]["text"] += " " + w[4]
                cells[-1]["x1"] = w[2]
            else:
                cells.append({"x0": w[0], "x1": w[2], "text": w[4]})
        out.append({"y0": min(w[1] for w in ws), "y1": max(w[3] for w in ws), "cells": cells})
    return out


def borderless_tables(page):
    """Tables printed as aligned columns without lines (pdf 52 ignition key positions):
    >= 4 rows with >= 3 cells whose starts line up in >= 3 columns; one 1-cell row (group label) may sit
    between them. Two-column body text, numbered lists and label : value lists are rejected."""
    R = page.rect
    rows = [r for r in text_rows(page)
            if r["y0"] > R.height * HEADER_BAND and r["y1"] < R.height * (1 - FOOTER_BAND)]
    found, run = [], []

    def flush():
        while run and len(run[-1]["cells"]) < 3:
            run.pop()
        multi = [r for r in run if len(r["cells"]) >= 3]
        if len(multi) < 4:
            return
        xs = sorted(c["x0"] for r in multi for c in r["cells"])
        groups = []
        for x in xs:
            if groups and x - groups[-1][-1] <= COL_TOL:
                groups[-1].append(x)
            else:
                groups.append([x])
        cols = [sum(g) / len(g) for g in groups if len(g) >= max(2, len(multi) // 3)]
        if len(cols) < 3:
            return
        aligned = sum(all(any(abs(c["x0"] - x) <= COL_TOL for x in cols) for c in r["cells"]) for r in multi)
        texts = [c["text"] for r in multi for c in r["cells"]]
        short = sum(len(t) <= 25 for t in texts) / len(texts)
        width = max(c["x1"] for r in run for c in r["cells"]) - min(c["x0"] for r in run for c in r["cells"])
        marker_col = any(sum(bool(re.fullmatch(r"\d{1,2}[.)]?|[•●*:-]|[a-z][.)]", c["text"]))
                             for r in multi for c in r["cells"] if abs(c["x0"] - x) <= COL_TOL) >= 0.6 * len(multi)
                         for x in cols)
        if aligned / len(multi) >= 0.8 and width >= R.width * 0.45 and short >= 0.6 and not marker_col:
            found.append((cols, list(run)))

    for r in rows:
        two_short = len(r["cells"]) < 3 and run and len(run[-1]["cells"]) < 3
        if run and (r["y0"] - run[-1]["y1"] > 12 or two_short):
            flush()
            run = []
        if run or len(r["cells"]) >= 3:
            run.append(r)
    flush()
    return found


def table_markdown(cols, run):
    lines = []
    for r in run:
        row = [""] * len(cols)
        for c in r["cells"]:
            j = min(range(len(cols)), key=lambda k: abs(cols[k] - c["x0"]))
            row[j] = (row[j] + " " + c["text"]).strip()
        lines.append("|" + "|".join(row) + "|")
    lines.insert(1, "|" + "|".join(["---"] * len(cols)) + "|")
    return "\n".join(lines)


def put_table(md, table_md, run):
    """Replace the scrambled text lines of the table with the rebuilt table."""
    words = set(norm(" ".join(c["text"] for r in run for c in r["cells"])).split())
    lines, out, at = md.splitlines(), [], None
    for line in lines:
        w = norm(line).split()
        if (not line.lstrip().startswith(("!", "|", "<")) and len(w) >= 2
                and sum(x in words for x in w) / len(w) >= 0.7):
            if at is None:
                at = len(out)
            continue
        out.append(line)
    if at is None:
        return md
    out[at:at] = ["", table_md, ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ---------------------------------------------------------------- fix 3: reading order

def order_keys(md):
    keys = []
    for line in md.splitlines():
        if line.lstrip().startswith(("|", "!", "<")):
            continue
        k = norm(line)
        if len(k) >= 25:
            keys.append(k[:30])
    return keys


def disorder(md_a, md_b):
    """How many paragraphs of md_a are out of order compared with md_b (len - longest increasing run)."""
    pos = {}
    for i, k in enumerate(order_keys(md_b)):
        pos.setdefault(k, i)
    seq = [pos[k] for k in order_keys(md_a) if k in pos]
    tails = []
    for x in seq:                                   # longest increasing subsequence
        j = bisect.bisect_left(tails, x)
        tails[j:j + 1] = [x]
    return len(seq) - len(tails)


def text_len(md):
    md = IMG_REF.sub("", PIC_TEXT.sub(lambda m: m.group(1), md))
    return len(norm(md))


def choose_order(rec, plain_md):
    """Use the plain-mode text instead of the layout text when
       a) the page is flagged and plain mode has fewer problems, or
       b) the page has no table, the two modes disagree on paragraph order, plain mode has no more problems,
          and both versions contain about the same text.
    Plain mode follows the PDF's own text order, which was correct on every page we checked by hand."""
    lay = rec["markdown"]
    if not plain_md:
        return None
    ps_plain, ps_lay = problem_score(plain_md), problem_score(lay)
    if rec["flags"] and ps_plain < ps_lay:
        return f"plain_mode (was {','.join(rec['flags'])})"
    has_table = any(k == "table" for k, _ in split_tables(lay))
    ratio = text_len(plain_md) / max(text_len(lay), 1)
    if not has_table and ps_plain <= ps_lay and 0.8 <= ratio <= 1.6 and disorder(lay, plain_md) > 0:
        return "plain_mode (order)"
    return None


# ---------------------------------------------------------------- main

def run(pdf, out_root, pages_spec, min_img):
    out_dir = out_root / "pymupdf" / pdf.stem
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(pdf) as d:
        page_ids = parse_range(pages_spec, d.page_count)
    meta = read_metadata(pdf, page_ids)
    print(f"TOC: {len(meta['toc_sections'])} sections, {len(meta['toc_chapters'])} chapters")

    t0 = time.perf_counter()
    doc, chunks = parse_layout(pdf, page_ids, img_dir)
    parse_secs = time.perf_counter() - t0

    t1 = time.perf_counter()
    stats = Counter()
    removed = Counter()
    tracker = PageTracker(meta)
    records = []
    for pno in sorted(chunks):
        rec = tracker.page_meta(pno)
        md = add_figures_and_captions(chunks[pno]["text"], doc[pno - 1], chunks[pno], img_dir, pdf.name, stats)
        md = clean_page(md, out_dir, rec, meta["chapter_labels"], min_img, removed)
        rec.update(flags=detect_flags(md), fix=None, empty=not md, markdown=md)
        records.append(rec)
    doc.close()

    plain = parse_plain(pdf, page_ids)
    for rec in records:
        if rec["empty"]:
            continue
        plain_md = clean_page(plain.get(rec["pdf_page"], ""), out_dir, rec, meta["chapter_labels"], 0, Counter())
        plain_md = re.sub(r"\n{3,}", "\n\n", IMG_REF.sub("", plain_md)).strip()
        fix = choose_order(rec, plain_md)
        if fix:
            for m in IMG_REF.finditer(rec["markdown"]):        # keep the layout-mode images + captions
                plain_md = insert_image(plain_md, m.group(0), m.group(1))
            plain_words = set(norm(plain_md).split())
            for m in PIC_TEXT.finditer(rec["markdown"]):       # keep diagram labels plain mode did not read
                words = norm(m.group(1)).split()
                if words and sum(w not in plain_words for w in words) / len(words) > 0.5:
                    plain_md = plain_md.rstrip() + "\n\n" + m.group(0)
            rec.update(markdown=plain_md, flags=detect_flags(plain_md), fix=fix)
            stats["pages_switched_to_plain_order"] += 1

    with pymupdf.open(pdf) as fresh:                          # fix 4: tables without ruling lines
        for rec in records:
            if rec["empty"] or any(k == "table" for k, _ in split_tables(rec["markdown"])):
                continue
            page = fresh[rec["pdf_page"] - 1]
            if page.rotation:
                continue
            boxes = chunks[rec["pdf_page"]].get("page_boxes") or []
            pics = [b["bbox"] for b in boxes if b["class"] in ("picture", "table")]
            for cols, run in borderless_tables(page):
                area = pymupdf.Rect(min(c["x0"] for r in run for c in r["cells"]), run[0]["y0"],
                                    max(c["x1"] for r in run for c in r["cells"]), run[-1]["y1"])
                if any(overlap(area, p) / area.get_area() > 0.3 for p in pics):   # labels inside a picture
                    continue
                new_md = put_table(rec["markdown"], table_markdown(cols, run), run)
                if new_md != rec["markdown"]:
                    rec.update(markdown=new_md, flags=detect_flags(new_md))
                    stats["borderless_tables_rebuilt"] += 1
    fix_secs = time.perf_counter() - t1

    write_outputs(out_dir, "pymupdf4llm+layout", pdf, records, meta, parse_secs, removed,
                  extra={"fix_seconds": round(fix_secs, 1), "fixes": dict(stats)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=Path("parsed"))
    ap.add_argument("--pages", help="1-based PDF pages, e.g. '135-147' or '45,62,103'")
    ap.add_argument("--min-img", type=int, default=60, help="drop images smaller than this (px) on either side")
    args = ap.parse_args()
    run(args.pdf, args.out, args.pages, args.min_img)


if __name__ == "__main__":
    main()
