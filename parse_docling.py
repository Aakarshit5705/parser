"""
Docling PDF -> markdown for RAG (no LLM anywhere). Generic: nothing here is specific to one PDF.

  1. Metadata from the PDF: sections (bookmarks -> contents page -> headings), printed page numbers,
     repeated header/footer lines.
  2. Docling: TableFormer ACCURATE, picture images, OCR only if the PDF has no text layer (--ocr auto).
  3. Markdown per page from Docling's items. Fixes, all from the PDF itself:
       - labels printed inside pictures kept as a searchable picture-text block
       - tables with merged rows/columns re-read from the ruling lines drawn in the PDF
       - a 'table' that is really a diagram saved as a picture
       - 'Label' / ': value' spec sheets re-paired, or rebuilt from word positions
       - text Docling dropped added back from the text layer
  4. Clean: headers/footers, contents tables, blank forms, tiny images, split sentences, missing captions.
  5. Flag pages that still look wrong: reading_order / orphan_values.

Run:   python parse_docling.py file.pdf [--pages 135-147] [--ocr auto|on|off]
Output: parsed/docling/<name>/  document.md, pages.jsonl, report.json, images/
"""

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode

try:                                                    # moved between Docling versions
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
except ImportError:
    from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import (DocItemLabel, ListItem, PictureItem, SectionHeaderItem, TableItem,
                                    TextItem, TitleItem)

IMG_DPI = 150
BAND = 0.10                       # top / bottom 10% of a page = running header / footer zone
CELL_GAP = 12                     # pt: a wider gap between words starts a new cell

DOTS = re.compile(r"\.{5,}")
LOWER_START = re.compile(r"^\s*(?:[-*]\s+)?[a-z]{2,}\b")
ROMAN_ITEM = re.compile(r"^\s*(?:[-*]\s+)?(?:[ivx]+[.)]|[a-z][.)])\s")
NUM_ITEM = re.compile(r"^\s*(?:[-*]\s*)?\d{1,2}[.)]\s")
IMG_REF = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
PIC_TEXT = re.compile(r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", re.S)
SEPARATOR = re.compile(r"^\s*\|[\s\-:|]+\|\s*$")
ROMAN = re.compile(r"^(?=[ivxlcdm]+$)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$", re.I)
SEC_NO = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(\S.*)$")
TOC_ENTRY = re.compile(r"^(?P<title>.*?\S)\s*(?:\.{3,}|…{2,}|_{3,}|·{3,}|\s{3,}|\t)\s*"
                       r"(?P<page>\d{1,4}|[ivxlcdm]{1,7})\s*$", re.I)
PAGE_OF = re.compile(r"\bpage\s+(\d{1,4})(?:\s*(?:of|/)\s*\d{1,4})?\b", re.I)
HEADING = re.compile(r"^(?:#{1,6}\s+(.+)|\*\*([^*].{1,80}?)\*\*)\s*$")
LABEL = re.compile(r"^[A-Za-z][^\d:|#!<]{0,58}$")       # 'Max. Torque', 'No. of Cylinders'
UNITS = {"mm", "cm", "m", "km", "in", "ft", "kg", "g", "gm", "mg", "t", "l", "ml", "litre", "litres", "liter",
         "liters", "v", "a", "ah", "w", "kw", "hp", "rpm", "nm", "mkg", "bar", "psi", "kpa", "mpa", "pa", "kmph", "kph",
         "mph", "cc", "%", "sq", "deg", "°c", "°f", "hz", "mb", "gb", "s", "min", "h", "hrs", "to", "-", "x", "nos"}
SKIP_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
PLAIN_BULLETS = {"", "-", "*", "•", "·", "◦", "▪", "–"}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def norm_digits(s):
    return re.sub(r"\d+", "#", norm(s))


def words(s):
    return re.findall(r"[a-z0-9]{2,}", norm(s))


def share(ws, vocab):
    """Fraction of the words ws found in vocab."""
    return sum(w in vocab for w in ws) / len(ws) if ws else 0


def split_number(title):
    m = SEC_NO.match(title)
    return (m.group(1), m.group(2).strip()) if m else (None, title.strip())


def mid(r):
    return (r.tl + r.br) / 2


# ================================================================ metadata

def page_lines(page, y0=None, y1=None, join=True):
    """Text lines (x0, y0, text) of a page or a band; join=True joins lines on the same baseline."""
    R = page.rect                                           # display coordinates (rotated pages too)
    clip = pymupdf.Rect(0, R.height * y0, R.width, R.height * y1) * page.derotation_matrix if y0 is not None else None
    boxes = [(pymupdf.Rect(l["bbox"]) * page.rotation_matrix, "".join(s["text"] for s in l["spans"]).strip())
             for b in page.get_text("dict", clip=clip)["blocks"] for l in b.get("lines", [])]
    raw = sorted(([r.x0, r.y0, r.y1, t] for r, t in boxes), key=lambda x: (round(x[2]), x[0]))
    out = []
    for x0, ya, yb, t in raw:
        if not t:
            continue
        if join and out and abs(out[-1][3] - yb) < 3:
            out[-1][2] += " " + t
        else:
            out.append([x0, ya, t, yb])
    return [(x0, ya, t) for x0, ya, t, _ in out]


def band_lines(page):
    return [t for y0, y1 in ((0, BAND), (1 - BAND, 1)) for _, _, t in page_lines(page, y0, y1, join=False)]


def detect_furniture(doc, page_ids):
    """Header/footer lines repeated on >= 10% of pages (min 3); digits count as '#' ('Page # of #')."""
    counts = Counter()
    for i in page_ids:
        counts.update({norm_digits(t) for t in band_lines(doc[i])})
    need = max(3, 0.10 * len(page_ids))
    return {t for t, c in counts.items() if c >= need and (len(t) >= 2 or t == "#") and len(t.split()) <= 12}


def page_number_candidates(page):
    """Lines in the bands that hold only a page number: 'Page 12 of 67', '12', '- 12 -', 'iv'."""
    cands = []
    for t in band_lines(page):
        m = PAGE_OF.search(t)
        if m:
            return [m.group(1)]
        tok = re.sub(r"^[-–—|\s]+|[-–—|\s]+$", "", t)
        if (tok.isdigit() and len(tok) <= 4) or ROMAN.match(tok):
            cands.append(tok.lower())
    return cands


def roman_value(t):
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    return sum(-vals[a] if b != " " and vals.get(b, 0) > vals[a] else vals[a] for a, b in zip(t, t[1:] + " "))


def resolve_page_numbers(cands, window=5):
    """Printed page per PDF page: the offset (printed - pdf page) its neighbours (+-5) agree on wins.
    Pages without one get it inferred from the nearest resolved page (marked inferred)."""
    pages = sorted(cands)
    offs = {p: {int(t) - p for t in cands[p] if t.isdigit()} for p in pages}
    picked = {}
    for p in pages:
        best, score = None, 0
        for o in offs[p]:
            s = sum(1 for q in pages if q != p and abs(q - p) <= window and o in offs[q])
            if s > score:
                best, score = o, s
        if best is not None and (score >= 2 or len(offs[p]) == 1):
            picked[p] = best
    for p in list(picked):                     # a lone number far from its neighbours' offset is dropped
        near = [picked[q] for q in picked if q != p and abs(q - p) <= window]
        if near and min(abs(picked[p] - o) for o in near) > 3:
            del picked[p]
    out, first = {}, min(picked) if picked else None
    for p in pages:
        if p in picked:
            out[p] = (str(p + picked[p]), False)
            continue
        roman = [t for t in cands[p] if not t.isdigit() and roman_value(t) <= 60 and (len(t) > 1 or t in "ivx")
                 and any(abs((roman_value(t) - p) - (roman_value(u) - q)) <= 1
                         for q in pages if q != p and abs(q - p) <= 3 for u in cands[q] if not u.isdigit())]
        if roman and (first is None or p < first):
            out[p] = (roman[-1], False)
            continue
        prev, nxt = [q for q in picked if q < p], [q for q in picked if q > p]
        q = max(prev) if prev else (min(nxt) if nxt else None)
        val = p + picked[q] if q is not None else 0
        out[p] = (str(val), True) if val > 0 else (None, False)
    return out


def parse_contents(doc):
    """Entries {'no','title','level','label'} from CONTENTS pages (>= 4 'title ... page' lines)."""
    entries, misses, last_page = [], 0, -1
    for i in range(min(doc.page_count, max(20, doc.page_count // 10))):
        lines, merged, k = page_lines(doc[i]), [], 0
        while k < len(lines):                               # number on its own line + title on the next
            x0, _, t = lines[k]
            if re.fullmatch(r"\d{1,2}(?:\.\d{1,2}){0,3}\.?", t) and k + 1 < len(lines):
                merged.append((x0, f"{t} {lines[k + 1][2]}"))
                k += 2
            else:
                merged.append((x0, t))
                k += 1
        found = []
        for x0, t in merged:
            m = TOC_ENTRY.match(t)
            if m and not re.fullmatch(r"[\d\s.]+", m.group("title")):
                no, title = split_number(re.sub(r"[.\s]+$", "", m.group("title")))
                found.append({"no": no, "title": title, "x0": x0, "label": m.group("page").lower()})
            elif c := re.match(r"^(\d{1,2})\.?\s+([A-Za-z][^.]{1,60})$", t):     # chapter line without page
                found.append({"no": c.group(1), "title": c.group(2).strip(), "x0": x0, "label": None})
        if sum(1 for e in found if e["label"]) >= 4:
            entries, last_page, misses = entries + found, i, 0
        elif entries:
            misses += 1
            if misses >= 2:
                break
    seen, uniq = set(), []                                  # chapter divider pages repeat the contents
    for e in entries:
        if (e["no"], norm(e["title"])) not in seen:
            seen.add((e["no"], norm(e["title"])))
            uniq.append(e)
    if not uniq:
        return [], -1
    xs = sorted({round(e["x0"] / 6) for e in uniq if not e["no"]})
    for k, e in enumerate(uniq):
        e["level"] = len(e["no"].split(".")) if e["no"] else xs.index(round(e["x0"] / 6)) + 1
        if e["label"] is None:                              # chapter line: page of the next entry
            e["label"] = next((x["label"] for x in uniq[k + 1:] if x["label"]), None)
    return uniq, last_page


def locate_by_text(doc, entries, start):
    """No usable printed numbers: find each title in the page text, in order."""
    texts = {i: " " + norm(doc[i].get_text()) + " " for i in range(start, doc.page_count)}
    pos = start
    for e in entries:
        key = " " + norm(e["title"]) + " "
        hit = next((i for i in range(pos, doc.page_count) if key in texts[i]), None)
        if hit is not None:
            e["pdf_page"], pos = hit + 1, hit


def read_metadata(pdf, page_ids):
    doc = pymupdf.open(pdf)
    printed = resolve_page_numbers({i + 1: page_number_candidates(doc[i]) for i in page_ids})
    furniture = detect_furniture(doc, page_ids)
    source, entries = "headings", []
    outline = doc.get_toc(simple=True)
    if len(outline) >= 3:
        source = "bookmarks"
        for level, title, page in outline:
            no, t = split_number(title)
            entries.append({"no": no, "title": t, "level": level, "pdf_page": page if page > 0 else None})
    else:
        entries, toc_last = parse_contents(doc)
        if entries:
            source = "contents"
            numeric = {int(p): pno for pno, (p, _) in printed.items() if p and p.isdigit()}
            if len(numeric) >= 0.5 * len(page_ids):           # 'Title .... 43' -> pdf page printed '43'
                first = {}
                for p_num, pno in sorted(numeric.items(), key=lambda x: x[1]):
                    first.setdefault(p_num, pno)
                for e in entries:
                    if e["label"] and e["label"].isdigit():
                        tgt = int(e["label"])
                        e["pdf_page"] = first.get(tgt) or next(
                            (pno for p_num, pno in sorted(first.items()) if p_num >= tgt), None)
            else:
                locate_by_text(doc, entries, toc_last + 1)
    key = lambda t: " ".join(re.sub(r"s$", "", w) for w in norm(t).split())    # 'Coolant' = 'Coolants'
    numbered = {key(f"{e['no']} {e['title']}"): j for j, e in enumerate(entries) if e["no"]}
    headers = {}
    for i in page_ids:          # running header naming a numbered entry, or the title of a chapter cover page
        R = doc[i].rect
        body = [numbered.get(key(t)) for _, y, t in page_lines(doc[i]) if R.height * BAND <= y <= R.height * (1 - BAND)]
        chapters = [j for j in body if j is not None and entries[j]["level"] == 1]
        headers[i + 1] = [numbered[key(t)] for t in band_lines(doc[i]) if key(t) in numbered] + \
                         (chapters if len(chapters) == 1 and chapters[0] in body[:3] else [])
    doc.close()

    page_sections, stack, k = {}, [], 0
    placed = sorted((e for e in entries if e.get("pdf_page")), key=lambda e: e["pdf_page"])
    for p1 in sorted(i + 1 for i in page_ids) if entries else []:
        on_page = []
        while k < len(placed) and placed[k]["pdf_page"] <= p1:
            e = placed[k]
            stack = [s for s in stack if s["level"] < e["level"]] + [e]
            if e["pdf_page"] == p1:
                on_page.append(e)
            k += 1
        page_stack = list(stack)
        for j in headers.get(p1, []):           # running header naming a numbered entry ('4.15 Electricals')
            if entries[j] not in page_stack:
                page_stack = [entries[j]]
                for e in reversed(entries[:j]):
                    if e["level"] < page_stack[0]["level"]:
                        page_stack.insert(0, e)
        page_sections[p1] = (page_stack, on_page)
    return {"printed": printed, "furniture": furniture, "section_source": source,
            "entries": entries, "page_sections": page_sections}


def page_meta(meta, pno):
    stack, on_page = meta["page_sections"].get(pno, ([], []))
    sec = stack[-1] if stack else {}
    printed, inferred = meta["printed"].get(pno, (None, False))
    return {"pdf_page": pno, "printed_page": printed, "printed_page_inferred": inferred,
            "chapter": stack[0]["title"] if stack else None, "section_no": sec.get("no"),
            "section_title": sec.get("title"), "section_path": [s["title"] for s in stack],
            "sections_on_page": [s["title"] for s in on_page]}


# ================================================================ cleaning

def strip_header_lines(md, sec_no, title, furniture):
    """Drop running headers/footers: lines made of repeated band lines, or the page's own section header."""
    titles = [norm(title)] if title else []
    targets = {f"{norm(sec_no)} {t}" for t in titles} if sec_no else set()
    furn = sorted((f for f in furniture if len(f) >= 4), key=len, reverse=True)
    out, end = [], "<!-- End of picture text -->"

    def cut_header(item):       # picture text holding a clipped running header ('5 Electricals' of '4.15 Electricals')
        nd = norm_digits(norm(item))
        return nd.startswith("#") and any(f != nd and f.endswith(" " + nd) for f in furniture)
    for line in md.splitlines():
        if "<br>" in line:
            line = "<br>".join(t for t in line.split("<br>") if not cut_header(t))
            if line.strip() in ("", end):
                line = end
        bare = norm(re.sub(r"^#+\s*", "", line.replace(end, "")))
        if bare:
            rest = norm_digits(bare)
            for f in furn:
                rest = rest.replace(f, " ")
            if (not rest.strip() or norm_digits(bare) in furniture or bare in targets
                    or (sec_no and bare.startswith(norm(sec_no) + " ")
                        and any(t in bare and len(bare) <= len(t) + 45 for t in titles))):
                if end in line:                             # keep the picture text block closed
                    out.append(end)
                continue
        out.append(line)
    if not any(l.strip() and l.strip() != end for l in out):  # a cover page: keep its title
        return "\n\n".join(l for l in md.splitlines() if l.startswith("#"))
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
    return [[re.sub(r"<br\s*/?>", " ", c).strip() for c in l.strip().strip("|").split("|")]
            for l in lines if not SEPARATOR.match(l)]


def rows_markdown(rows, head=None):
    """Rows -> markdown table; columns empty in every row are dropped."""
    ncols = max(len(r) for r in rows + ([head] if head else []))
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    keep = [j for j in range(ncols) if any(r[j] for r in rows)]
    rows = [[r[j] for j in keep] for r in rows]
    head = [head[j] or f"Column {j + 1}" for j in keep] if head else rows.pop(0)
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(keep)] + ["| " + " | ".join(r) + " |" for r in rows]


def is_blank_form(rows):
    """Service-record forms: (almost) all cells empty, columns after the first two empty,
    or a 1-2 row header without numbers."""
    if not rows:
        return True
    cells = [c for r in rows for c in r]
    if sum(1 for c in cells if not c) / len(cells) > 0.85:
        return True
    if max(len(r) for r in rows) >= 4:
        filled = sum(1 for r in rows if any(r[2:]))
        if len(rows) >= 5 and filled / len(rows) <= 0.2:
            return True
        if len(rows) <= 2 and not any(re.search(r"\d", c) for c in cells):
            return True
    return False


def filled_columns(rows):
    """Pre-filled form ('At km | Type' printed, 'Date | Signature' empty): keep the filled columns."""
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    data = [r for r in rows[1:] if any(r)]
    if (sum(1 for j in range(ncols) if any(r[j] for r in data)) < 2
            or sum(1 for r in data if any(re.search(r"\d", c) for c in r)) < 3):
        return None
    return rows_markdown(data, head=rows[0])


def clean_tables(md, removed):
    out = []
    for kind, lines in split_tables(md):
        if kind == "table":
            if sum(1 for l in lines if DOTS.search(l)) >= 3:
                removed["toc_tables"] += 1
                continue
            if is_blank_form(rows := table_rows(lines)):
                kept = filled_columns(rows)
                removed["form_tables_empty_columns_dropped" if kept else "blank_form_tables"] += 1
                out += kept or []
                continue
        out += lines
    return "\n".join(out)


def clean_images(md, out_dir, min_px, removed):
    """Image paths relative to document.md; tiny images (icons, bullets) dropped and deleted."""
    def fix(m):
        p = Path(m.group(2))
        if not p.is_absolute() and not p.exists():
            p = out_dir / p
        try:
            rel = os.path.relpath(p.resolve(), out_dir.resolve()).replace(os.sep, "/")
        except ValueError:
            rel = str(p)
        path = out_dir / rel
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
        return f"![{m.group(1)}]({rel})"
    return IMG_REF.sub(fix, md)


def is_figure_line(line):
    """Picture-text / formula blocks, italic captions, bold table captions: not part of the running text."""
    s = line.strip()
    return s.endswith("-->") or bool(re.fullmatch(r"\*[^*].*\*|\*\*.*\*\*", s))


def merge_continuation(lines, line):
    """Join a line starting mid-sentence to the unfinished line before it (up to 3 lines back;
    the lines in between move after it)."""
    for j in reversed([k for k in range(len(lines)) if lines[k].strip()][-3:]):
        prev = lines[j].rstrip()
        if prev.lstrip().startswith(("|", "#", "!", "<")) or is_figure_line(prev):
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
    def pic(m):                                             # picture text holding only a page number
        inner = re.sub(r"<br>", " ", m.group(1)).strip()
        if not inner or (printed_page and inner == printed_page) or re.fullmatch(r"\d{1,3}", inner):
            removed["junk_picture_text"] += 1
            return ""
        return m.group(0)
    lines = []
    for line in PIC_TEXT.sub(pic, md).splitlines():
        if re.fullmatch(r"\s*\d{1,3}\s*", line) and (printed_page is None or line.strip() == printed_page):
            removed["stray_page_numbers"] += 1
        elif LOWER_START.match(line) and not ROMAN_ITEM.match(line) and merge_continuation(lines, line):
            removed["merged_split_sentences"] += 1
        else:
            lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def caption_fallback(md, removed):
    """Image without a caption -> the short line right after it (after its picture-text block)."""
    lines = md.splitlines()
    for i, line in enumerate(lines):
        m = IMG_REF.fullmatch(line.strip())
        if not m or m.group(1).strip():
            continue
        j, in_pic = i + 1, False
        while j < len(lines):
            t = lines[j].strip()
            if t.startswith("<!-- Start of picture text") or in_pic:
                in_pic = "End of picture text" not in t
            elif t:
                break
            j += 1
        cap = lines[j].strip().strip("_").strip() if j < len(lines) else ""
        if cap.startswith("#") and cap in (l.strip() for l in lines[j + 1:]):    # heading repeated below:
            cap = cap.lstrip("#").strip()                                       # the first one is the caption
            lines[i] = f"![{cap.replace('[', '(').replace(']', ')')}]({m.group(2)})"
            lines[j] = f"*{cap}*"
            removed["captions_from_next_line"] += 1
        elif (0 < len(cap) <= 80 and len(cap.split()) <= 12 and not cap.startswith(("#", "|", "!", "<", "-", "*", "("))
                and not re.match(r"^\d{1,2}[.)]\s", cap) and not re.search(r"[.:;,]$", cap) and cap[0].isupper()):
            lines[i] = f"![{cap.replace('[', '(').replace(']', ')')}]({m.group(2)})"
            removed["captions_from_next_line"] += 1
    return "\n".join(lines)


def clean_page(md, out_dir, rec, furniture, min_img, removed):
    md = strip_header_lines(md, rec["section_no"], rec["section_title"], furniture)
    md = clean_images(clean_tables(md, removed), out_dir, min_img, removed)
    return caption_fallback(clean_misc(md, rec["printed_page"], removed), removed)


# ================================================================ problem flags

def problem_counts(md):
    """backwards: numbered list going backwards (not a restart at 1) or empty items;
    midsentence: a line starting mid-sentence after a finished one;
    orphan: text lines that are only numbers / units (values cut off from their labels)."""
    text = [l for k, ls in split_tables(md) if k == "text" for l in ls]
    nums, backwards = {".": [], ")": []}, 0
    for l in text:
        if re.match(r"^\s*(?:[-*]\s*)?\d{1,2}[.)]\s*$", l):
            backwards += 1
        elif m := re.match(r"^\s*(?:[-*]\s*)?(\d{1,2})([.)])\s+\S", l):
            nums[m.group(2)].append(int(m.group(1)))
    backwards += sum(1 for seq in nums.values() for a, b in zip(seq, seq[1:]) if b < a and b != 1)
    body = [l for l in text if l.strip() and not IMG_REF.match(l.strip())]
    midsentence = sum(1 for prev, l in zip(body, body[1:]) if LOWER_START.match(l) and not ROMAN_ITEM.match(l)
                      and not is_figure_line(prev) and not NUM_ITEM.match(prev))
    orphan = 0
    for l in text:
        toks = re.sub(r"[*,;:()]", " ", l).split()
        if len(toks) >= 2 and sum(1 for t in toks if re.fullmatch(r"[\d.\-±/]+", t) or t.lower() in UNITS) >= 0.7 * len(toks):
            orphan += 1
    return backwards, midsentence, orphan


def detect_flags(md):
    if not md:
        return []
    backwards, midsentence, orphan = problem_counts(md)
    return ["reading_order"] * bool(backwards or midsentence) + ["orphan_values"] * (orphan >= 2)


def problem_score(md):
    backwards, midsentence, orphan = problem_counts(md)
    return 2 * backwards + midsentence + (orphan if orphan >= 2 else 0)


# ================================================================ output

def sections_from_headings(records):
    """No bookmarks and no contents page: a page's section is its first heading, else the previous one."""
    current = None
    for r in records:
        heads = []
        for line in r["markdown"].splitlines():
            if m := HEADING.match(line.strip()):
                t = re.sub(r"<[^>]+>|\*+", "", m.group(1) or m.group(2)).strip()
                if 2 < len(t) <= 80:
                    heads.append(t)
        first_line = next((l.strip() for l in r["markdown"].splitlines() if l.strip()), "")
        if heads and HEADING.match(first_line):
            current = heads[0]
        no, title = split_number(current) if current else (None, None)
        r.update(section_no=no, section_title=title, section_path=[title] if title else [],
                 chapter=title, sections_on_page=heads)
        current = heads[-1] if heads else current


def write_outputs(out_dir, pdf, records, meta, removed, extra):
    if meta["section_source"] == "headings":
        sections_from_headings(records)
    with open(out_dir / "pages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    with open(out_dir / "document.md", "w", encoding="utf-8") as f:
        for r in records:
            if not r["empty"]:
                sec = " ".join(x for x in (r["section_no"], r["section_title"]) if x) or None
                f.write(f"\n<!-- pdf_page={r['pdf_page']} printed_page={r['printed_page']} "
                        f"section={sec} flags={','.join(r['flags']) or '-'} -->\n{r['markdown']}\n")

    all_md = "\n".join(r["markdown"] for r in records)
    flagged = [{"pdf_page": r["pdf_page"], "printed_page": r["printed_page"],
                "section": r["section_no"] or r["section_title"], "flags": r["flags"], "fix": r.get("fix")}
               for r in records if r["flags"] or r.get("fix")]
    report = {
        "parser": "docling",
        "pdf": pdf.name,
        "pages_parsed": len(records),
        "parse_seconds": extra.pop("parse_seconds"),
        "section_source": meta["section_source"],
        "sections_listed": len(meta["entries"]),
        "sections_not_located": [e["title"] for e in meta["entries"] if not e.get("pdf_page")],
        "header_footer_lines_removed": sorted(meta["furniture"]),
        "pages_without_section": [r["pdf_page"] for r in records if not r["section_title"]],
        "pages_without_printed_number": [r["pdf_page"] for r in records if not r["printed_page"]],
        "empty_pages_after_cleaning": [r["pdf_page"] for r in records if r["empty"]],
        "image_refs_in_md": len(IMG_REF.findall(all_md)),
        "tables_in_md": sum(1 for r in records for k, _ in split_tables(r["markdown"]) if k == "table"),
        "headings_in_md": sum(1 for l in all_md.splitlines() if re.match(r"^#{1,6}\s", l)),
        "removed": dict(removed),
        "pages_still_flagged": [r["pdf_page"] for r in records if r["flags"]],
        "flagged_or_fixed_pages": flagged,
        **extra,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "flagged_or_fixed_pages"}, indent=2))
    print(f"Flagged / fixed pages ({len(flagged)}):")
    for fp in flagged:
        print(f"  pdf {fp['pdf_page']:>3}  p.{fp['printed_page']}  sec {fp['section']}  "
              f"flags={fp['flags'] or '-'}  fix={fp['fix'] or '-'}")
    print(f"Output: {out_dir}")


# ================================================================ Docling

def convert(pdf, page_ids, ocr):
    opts = PdfPipelineOptions()
    opts.do_ocr = ocr
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    opts.generate_picture_images = True
    opts.images_scale = IMG_DPI / 72
    opts.accelerator_options = AcceleratorOptions(num_threads=os.cpu_count() or 4, device=AcceleratorDevice.AUTO)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    return conv.convert(str(pdf), page_range=(page_ids[0] + 1, page_ids[-1] + 1)).document


def item_rect(doc, item):
    """Docling bbox (bottom-left origin) -> PyMuPDF rect (top-left origin)."""
    prov = item.prov[0]
    page = doc.pages.get(prov.page_no)
    b = prov.bbox.to_top_left_origin(page_height=page.size.height) if page else prov.bbox
    return pymupdf.Rect(b.l, b.t, b.r, b.b)


def heading_level(text, docling_level, entry_levels):
    """Level of the matching bookmark / contents entry, else the section number depth, else Docling's."""
    no, title = split_number(text)
    return entry_levels.get(norm(title)) or entry_levels.get(norm(text)) or (len(no.split(".")) if no else
                                                                             docling_level or 1)


def list_line(item):
    text, marker = item.text.strip(), (item.marker or "").strip()
    return f"- {text}" if marker in PLAIN_BULLETS or text.startswith(marker) else f"{marker} {text}"


def is_picture_table(doc, item, pno, pdf_page):
    """<= 3 rows over >= 40% of a page full of vector drawings (a wiring sheet): a diagram, not a table."""
    page = doc.pages.get(pno)
    if page is None or item.data.num_rows > 3:
        return False
    area = page.size.width * page.size.height
    return (area > 0 and item.prov[0].bbox.area() / area >= 0.4
            and sum(len(d["items"]) for d in pdf_page.get_drawings()) >= 100)


def dedupe_table_cells(md):
    """Docling repeats a spanning cell in every column it covers: keep a long repeated text once per row,
    and a shorter one ('48. Sealing nut | 48. Sealing nut') once when the copies are side by side."""
    out = []
    for line in md.splitlines():
        if line.lstrip().startswith("|") and not SEPARATOR.match(line):
            cells, seen = line.strip().strip("|").split("|"), set()
            for i, c in enumerate(cells):
                if (len(c.strip()) > 15 and c.strip() in seen) or (
                        i and len(c.strip()) >= 8 and c.strip() == cells[i - 1].strip()
                        and sum(ch.isalpha() for ch in c) >= 0.6 * len(c.replace(" ", ""))):
                    cells[i] = " "
                seen.add(c.strip())
            line = "|" + "|".join(cells) + "|"
        out.append(line)
    return "\n".join(out)


def pair_label_values(md):
    """Spec pages: 'Max. Engine Output' / 'Max. Torque' / ': 95 kw' / ': 416 Nm' -> paired from the end."""
    blocks = [b.strip() for b in md.split("\n\n")]
    if not any(b.startswith(":") for b in blocks):
        return md
    out, labels, values = [], [], []

    def flush():
        n = min(len(labels), len(values))
        out.extend(labels[:len(labels) - n])
        out.extend(f"{l} : {v.lstrip(':').strip()}" for l, v in zip(labels[len(labels) - n:], values))
        out.extend(values[n:])
        labels.clear()
        values.clear()

    for b in blocks:
        if b.startswith(":") and labels:
            values.append(b)
        elif LABEL.match(b) and not b.endswith(".") and "\n" not in b:
            if values:
                flush()
            labels.append(b)
        else:
            flush()
            out.append(b)
    flush()
    return "\n\n".join(out)


def recover_missing_text(md, page, skip_rects, min_missing=15):
    """Safety net: text-layer lines (outside bands and pictures) whose words are mostly missing from the
    markdown are added back at the end of the page. Returns (markdown, words recovered)."""
    if page.rotation:
        return md, 0
    R, have, lines = page.rect, set(words(md)), []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            r, t = pymupdf.Rect(l["bbox"]), "".join(s["text"] for s in l["spans"]).strip()
            if t and R.height * BAND <= r.y1 and r.y0 <= R.height * (1 - BAND) \
                    and not any(sr.contains(mid(r)) for sr in skip_rects):
                lines.append((r, t))
    lines.sort(key=lambda x: (round(x[0].y0), x[0].x0))
    total, missing, paras, last = 0, 0, [], None
    for r, t in lines:
        ws = words(t)
        total += len(ws)
        if len(ws) < 2 or DOTS.search(t) or sum(w not in have for w in ws) / len(ws) < 0.6:
            continue
        missing += len(ws)
        if last is not None and 0 <= r.y0 - last.y1 < 1.5 * max(last.height, 1) and abs(r.x0 - last.x0) < 40:
            paras[-1] += " " + t
        else:
            paras.append(t)
        last = r
    if missing < max(min_missing, 0.05 * total):
        return md, 0
    return (md.rstrip() + "\n\n<!-- text recovered from the PDF text layer -->\n\n" + "\n\n".join(paras)).strip(), missing


def picture_text(pdf_page, rect, caption=""):
    """Labels printed inside a figure, from the PDF text layer (Docling leaves them out), as a picture-text
    block. Landscape pages: Docling's box may be in display or PDF coordinates - the one holding more text wins."""
    cap, found = norm(caption), []
    for box in [rect] + ([(rect * pdf_page.derotation_matrix).normalize()] if pdf_page.rotation else []):
        lines = [(pymupdf.Rect(l["bbox"]), " ".join("".join(s["text"] for s in l["spans"]).split()))
                 for b in pdf_page.get_text("dict", clip=box)["blocks"] for l in b.get("lines", [])]
        got = [t for r, t in lines if t and box.contains(mid(r)) and (not cap or norm(t) not in cap)]
        found = got if len(got) > len(found) else found
    if not found:
        return ""
    return "\n\n<!-- Start of picture text -->\n" + "<br>".join(found) + "<br><!-- End of picture text -->"


# ---- tables with merged rows / columns -> re-read from the ruling lines

def table_defects(rows):
    """Cells holding two cells: two marks ('● ●', 'O ●') or two numbered items ('6. Cap nuts 7. Rocker')."""
    return sum(1 for r in rows for c in r
               if (len(c.split()) >= 2 and all(len(t) == 1 and not t.isalnum() or t in "ODW" for t in c.split()))
               or re.search(r"(?:^|\s)\d{1,2}\.\s+[A-Za-z].*\s\d{1,2}\.\s+[A-Za-z]", c))


def ruled_grids(pdf_page):
    """Tables drawn with ruling lines, as (bbox, [(row bbox, cell boxes, cell texts)]) in display coordinates.
    PyMuPDF misses some grids on landscape (rotated) pages: those are read from an unrotated copy of the page
    and turned back (cells spanning rows / columns come back as None, like PyMuPDF's own rows)."""
    try:
        tabs = pdf_page.find_tables().tables
    except Exception:
        tabs = []
    grids = [(pymupdf.Rect(t.bbox), [(pymupdf.Rect(row.bbox), [pymupdf.Rect(c) if c else None for c in row.cells],
                                      [" ".join((c or "").split()) for c in texts])
                                     for row, texts in zip(t.rows, t.extract())]) for t in tabs]
    if grids or not pdf_page.rotation:
        return grids
    tmp = pymupdf.open()
    tmp.insert_pdf(pdf_page.parent, from_page=pdf_page.number, to_page=pdf_page.number)
    tmp[0].set_rotation(0)
    try:
        tabs = tmp[0].find_tables().tables
    except Exception:
        tabs = []
    snap = lambda vals: [v for k, v in enumerate(sorted(vals)) if k == 0 or v - sorted(vals)[k - 1] > 2]
    for t in tabs:
        cells = [pymupdf.Rect(c) * pdf_page.rotation_matrix for c in t.cells if c]
        xs = snap({round(v, 1) for c in cells for v in (c.x0, c.x1)})
        ys = snap({round(v, 1) for c in cells for v in (c.y0, c.y1)})
        rows = []
        for j in range(len(ys) - 1):
            boxes = []
            for i in range(len(xs) - 1):
                p = pymupdf.Point((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2)
                c = next((c for c in cells if c.contains(p)), None)
                boxes.append(c if c and abs(c.x0 - xs[i]) <= 2 and abs(c.y0 - ys[j]) <= 2 else None)
            texts = [" ".join(pdf_page.get_text("text", clip=b * pdf_page.derotation_matrix).split()) if b else ""
                     for b in boxes]
            rows.append((pymupdf.Rect(xs[0], ys[j], xs[-1], ys[j + 1]), boxes, texts))
        grids.append((pymupdf.Rect(xs[0], ys[0], xs[-1], ys[-1]), rows))
    return grids


def split_item_rows(pdf_page, grid_rows):
    """A ruled row whose first cell holds two numbered items on separate lines ('17.' / '18.', no line drawn
    between them) -> one row per item, split halfway between the item lines."""
    nums = [(pymupdf.Rect(w[:4]) * pdf_page.rotation_matrix, w[4]) for w in pdf_page.get_text("words")]
    nums = [r for r, t in nums if re.fullmatch(r"\d{1,3}[.)]", t) and r.width > r.height]
    out = []
    for row_box, boxes, texts in grid_rows:
        first = boxes[0]
        ys = sorted((r for r in nums if first and first.contains(mid(r))), key=lambda r: r.y0)
        ys = [r for k, r in enumerate(ys) if k == 0 or r.y0 - ys[k - 1].y0 > 3]
        if len(ys) < 2:
            out.append((row_box, boxes, texts))
            continue
        cuts = [row_box.y0] + [(a.y1 + b.y0) / 2 for a, b in zip(ys, ys[1:])] + [row_box.y1]
        for ya, yb in zip(cuts, cuts[1:]):
            sub = [pymupdf.Rect(b.x0, ya, b.x1, yb) if b else None for b in boxes]
            out.append((pymupdf.Rect(row_box.x0, ya, row_box.x1, yb), sub,
                        [" ".join(pdf_page.get_text("text", clip=b * pdf_page.derotation_matrix).split()) if b else ""
                         for b in sub]))
    return out


def merge_blank_columns(rows):
    """A column with no header whose cells never sit next to a filled cell on their left belongs to the
    column on its left ('After every 3 replacements' under FREQUENCY): merge it into that column."""
    head = next((r for r in rows if sum(1 for c in r if c) >= len(r) / 2), None)
    j = len(rows[0]) - 1 if rows else 0
    while head and j >= 1:
        if not head[j] and all(not r[j] or not r[j - 1] for r in rows):
            for r in rows:
                r[j - 1] = r[j - 1] or r[j]
                del r[j]
        j -= 1
    return rows


def ruled_rows(pdf_page, grid_rows):
    """Text running across column lines ('After e | very | 3 re | plac') is one cell: from the first column
    line that cuts a word to the end of that run of filled cells, re-read from the page."""
    hwords = [r for r in (pymupdf.Rect(w[:4]) * pdf_page.rotation_matrix for w in pdf_page.get_text("words"))
              if r.width > r.height]                       # horizontal words (column headers may be vertical)
    out = []
    for row_box, boxes, texts in grid_rows:
        texts = list(texts)
        inside = [r for r in hwords if row_box.contains(mid(r))]

        def cut(j):
            a, b = boxes[j], boxes[j + 1]
            if not (a and b and texts[j] and texts[j + 1]):
                return False
            return bool(re.search(r"[A-Za-z]$", texts[j]) and re.match(r"[a-z]", texts[j + 1])) or any(
                (pymupdf.Rect(r) & a).width > 0.15 * r.width and (pymupdf.Rect(r) & b).width > 0.15 * r.width
                for r in inside)

        j = 0
        while j < len(texts):
            k = j
            while k + 1 < len(texts) and texts[k] and texts[k + 1] and boxes[k] and boxes[k + 1]:
                k += 1
            cuts = [i for i in range(j, k) if cut(i)]
            if cuts:
                j, area = cuts[0], boxes[cuts[0]]
                for i in range(j + 1, k + 1):
                    area = area | boxes[i]
                    texts[i] = ""
                texts[j] = " ".join(pdf_page.get_text("text", clip=area * pdf_page.derotation_matrix).split())
            j = k + 1
        out.append(texts)
    return out


def ruled_table(pdf_page, rect, docling_rows):
    """Docling's table has defects -> the ruled table at the same place (or with the same words) if it has
    fewer defects and keeps >= 95% of Docling's words. None otherwise."""
    bad, want = table_defects(docling_rows), words(" ".join(c for r in docling_rows for c in r))
    if not bad or not want:
        return None
    tabs = ruled_grids(pdf_page)
    boxes = [rect] + ([(rect * pdf_page.rotation_matrix).normalize(), (rect * pdf_page.derotation_matrix).normalize()]
                      if pdf_page.rotation else [])
    best, best_cov = None, 0
    for bbox, grid_rows in tabs:
        rows = merge_blank_columns([r for r in ruled_rows(pdf_page, split_item_rows(pdf_page, grid_rows)) if any(r)])
        have = words(" ".join(c for r in rows for c in r))
        overlap = max((bbox & b).get_area() / max(b.get_area(), 1) for b in boxes)
        cov = share(want, set(have))
        if (overlap >= 0.6 or len(want) >= 0.6 * len(have)) and cov > best_cov:
            best, best_cov = rows, cov
    if best is None or best_cov < 0.95 or len(best) < 2 or table_defects(best) >= bad:
        return None
    return "\n".join(rows_markdown(best))


def drawn_segments(pdf_page, rect):
    """Horizontal (y, x0, x1) and vertical (x, y0, y1) ruling segments inside rect, display coordinates."""
    hs, vs = [], []
    for d in pdf_page.get_drawings():
        for it in d["items"]:
            if it[0] == "l":
                ends = [(it[1], it[2])]
            elif it[0] == "re":
                r = it[1]
                ends = [(r.tl, r.tr), (r.bl, r.br), (r.tl, r.bl), (r.tr, r.br)]
            else:
                continue
            for a, b in ends:
                a, b = a * pdf_page.rotation_matrix, b * pdf_page.rotation_matrix
                if not (rect + (-2, -2, 2, 2)).contains(a) or not (rect + (-2, -2, 2, 2)).contains(b):
                    continue
                if abs(a.y - b.y) < 1 and abs(a.x - b.x) > 5:
                    hs.append((a.y, min(a.x, b.x), max(a.x, b.x)))
                elif abs(a.x - b.x) < 1 and abs(a.y - b.y) > 5:
                    vs.append((a.x, min(a.y, b.y), max(a.y, b.y)))
    return hs, vs


def box_diagram(pdf_page, rect, doc, item):
    """A diagram drawn as boxes (fuse box, panel layout) that Docling read as a table whose cells run across
    the drawn lines ('PARK RH 5A FRONT FOG LAMP 10A'): the text of each drawn box, one box per line.
    None when the drawn lines agree with Docling's cells."""
    hs, vs = drawn_segments(pdf_page, rect)
    if len(hs) < 4 or len(vs) < 4:
        return None

    def box_of(r):                                      # nearest drawn line on each side of the word
        p = mid(r)
        left = max((x for x, y0, y1 in vs if x <= p.x and y0 - 1 <= p.y <= y1 + 1), default=None)
        right = min((x for x, y0, y1 in vs if x >= p.x and y0 - 1 <= p.y <= y1 + 1), default=None)
        top = max((y for y, x0, x1 in hs if y <= p.y and x0 - 1 <= p.x <= x1 + 1), default=None)
        bottom = min((y for y, x0, x1 in hs if y >= p.y and x0 - 1 <= p.x <= x1 + 1), default=None)
        return None if None in (left, right, top, bottom) else (round(top), round(left), round(bottom), round(right))

    ws = [(pymupdf.Rect(w[:4]) * pdf_page.rotation_matrix, w[4]) for w in pdf_page.get_text("words")]
    ws = [(r, t) for r, t in ws if rect.contains(mid(r))]
    keys = [box_of(r) for r, _ in ws]
    if not ws or sum(k is not None for k in keys) < 0.9 * len(ws):
        return None
    page, seen, split = doc.pages.get(item.prov[0].page_no), set(), 0
    for c in item.data.table_cells:                     # words in Docling cells that hold 2+ drawn boxes
        if not c.text.strip() or c.bbox is None:
            continue
        b = c.bbox.to_top_left_origin(page_height=page.size.height) if page else c.bbox
        cr = pymupdf.Rect(b.l, b.t, b.r, b.b)
        idx = [i for i, (r, _) in enumerate(ws) if keys[i] and i not in seen and cr.contains(mid(r))]
        seen.update(idx)
        split += len(idx) if len({keys[i] for i in idx}) > 1 else 0
    if split < 0.25 * len(ws) or any((g & rect).get_area() >= 0.5 * rect.get_area() for g, _ in ruled_grids(pdf_page)):
        return None                                     # a regular ruled grid is a table, not a diagram
    boxes = defaultdict(list)
    for (r, t), k in zip(ws, keys):
        if k:
            boxes[k].append((r, t))
    lines = []
    for k in sorted(boxes):
        bw = boxes[k]
        vertical = sum(r.height > r.width for r, t in bw if len(t) > 1) > len(bw) / 2
        order = (lambda x: (round(-mid(x[0]).y), x[0].x0)) if vertical else (lambda x: (round(mid(x[0]).y / 4), x[0].x0))
        lines.append(" ".join(t for _, t in sorted(bw, key=order)))
    return "<!-- Start of picture text -->\n" + "<br>".join(lines) + "<br><!-- End of picture text -->"


# ---- Docling tables whose rows / header do not follow the text lines on the page

ITEM_MARK = re.compile(r"^(?:\d{1,3}|[a-z]|[ivx]{1,4})[.)]$")


def cell_rect(doc, item, c):
    page = doc.pages.get(item.prov[0].page_no)
    b = c.bbox.to_top_left_origin(page_height=page.size.height) if page else c.bbox
    return pymupdf.Rect(b.l, b.t, b.r, b.b)


def text_lines(ws):
    """Words (rect, text) -> visual lines, top to bottom, each sorted left to right."""
    lines = []
    for r, t in sorted(ws, key=lambda w: mid(w[0]).y):
        if lines and abs(mid(r).y - mid(lines[-1][-1][0]).y) <= 3:
            lines[-1].append((r, t))
        else:
            lines.append([(r, t)])
    return [sorted(l, key=lambda w: w[0].x0) for l in lines]


def repair_table(pdf_page, rect, doc, item):
    """Re-read rows of a Docling table from the page's text lines where Docling's rows are off:
    two numbered items in one row ('c. Tie rod ball joints' + '3. Gear box'), a row starting with the tail of
    the row above, sub-rows stacked in one row (Headlamp / Instrument panel), a header with a title line or
    words in the wrong column, a spanning header repeated over ':' columns, and a second table (own columns)
    under a heading row ('WEIGHTS (kg)'). None when nothing needs changing."""
    grid = item.data.grid
    if not grid or not grid[0]:
        return None
    n = len(grid[0])
    rows = [[c.text.strip() for c in r] for r in grid]
    H = next((i for i, r in enumerate(grid) if not any(c.column_header for c in r)), len(grid))
    body = [(i, j, c) for i, r in enumerate(grid) for j, c in enumerate(r)
            if i >= H and c.bbox is not None and c.text.strip() and c.col_span == 1]
    if H == len(grid) or not body:
        return None
    spans = {}
    for i, j, c in body:
        r = cell_rect(doc, item, c)
        a, b = spans.get(j, (r.x0, r.x1))
        spans[j] = (min(a, r.x0), max(b, r.x1))

    def col_of(r):
        x = mid(r).x
        return min(spans, key=lambda j: 0 if spans[j][0] <= x <= spans[j][1] else min(abs(x - spans[j][0]),
                                                                                    abs(x - spans[j][1])))

    ws = [(pymupdf.Rect(w[:4]) * pdf_page.rotation_matrix, w[4]) for w in pdf_page.get_text("words")]
    ws = [(r, t) for r, t in ws if (rect + (-2, -2, 2, 2)).contains(mid(r)) and (len(t) < 3 or r.width >= r.height)]
    changed = False

    # header: a title line running across columns, or header words Docling put in the wrong column
    body_top = min(cell_rect(doc, item, c).y0 for r in grid[H:] for c in r if c.bbox is not None and c.text.strip())
    head_cells = [(j, c, cell_rect(doc, item, c)) for r in grid[:H] for j, c in enumerate(r) if c.bbox is not None]
    head_box = pymupdf.Rect(min(cr.x0 for *_, cr in head_cells), rect.y0, max(cr.x1 for *_, cr in head_cells),
                            body_top - 1) if head_cells else pymupdf.Rect()
    head_ws = [w for w in ws if head_box.contains(mid(w[0]))]
    wrong = any(not (c.start_col_offset_idx <= col_of(r) < c.start_col_offset_idx + c.col_span)
                for r, _ in head_ws for _, c, cr in head_cells if cr.contains(mid(r))
                and any(j in spans for j in range(c.start_col_offset_idx, c.start_col_offset_idx + c.col_span)))
    segs = []
    for line in text_lines(head_ws):
        cur = [line[0]]
        segs.append([cur])
        for w in line[1:]:
            if w[0].x0 - cur[-1][0].x1 > CELL_GAP:
                cur = [w]
                segs[-1].append(cur)
            else:
                cur.append(w)

    def overlaps(seg):
        x0, x1 = seg[0][0].x0, seg[-1][0].x1
        return [j for j, (a, b) in spans.items() if min(x1, b) - max(x0, a) > 0]

    title = [len(line) == 1 and len(overlaps(line[0])) >= 2 and min(spans) in overlaps(line[0]) for line in segs]
    if head_ws and (wrong or any(title)):
        head, prev_title = [], True
        for line, is_title in zip(segs, title):
            if is_title:
                head.append([" ".join(t for _, t in line[0])] + [""] * (n - 1))
            else:
                if prev_title:
                    head.append([""] * n)
                for seg in line:
                    j = max(overlaps(seg), key=lambda k: min(seg[-1][0].x1, spans[k][1]) - max(seg[0][0].x0, spans[k][0]),
                            default=col_of(seg[0][0]))
                    head[-1][j] = (head[-1][j] + " " + " ".join(t for _, t in seg)).strip()
            prev_title = is_title
        rows, H, changed = head + rows[H:], len(head), True

    # body rows re-read from their text lines
    out = rows[:H]
    k0 = len(grid) - len(rows[H:])                      # index in grid of the first body row
    for gi in range(k0, len(grid)):
        row = rows[H + gi - k0]
        cells = [cell_rect(doc, item, c) for c in grid[gi] if c.bbox is not None and c.row_span == 1 and c.text.strip()]
        lines = []
        if cells:
            box = pymupdf.Rect(min(c.x0 for c in cells), min(c.y0 for c in cells), max(c.x1 for c in cells),
                               max(c.y1 for c in cells))
            lines = text_lines([w for w in ws if pymupdf.Rect(rect.x0, box.y0 - 1, rect.x1, box.y1 + 1).contains(mid(w[0]))])
        marks = [ITEM_MARK.match(l[0][1]) is not None for l in lines]
        groups = []
        if any(marks[1:]):
            for l, m in zip(lines, marks):
                if m or not groups:
                    groups.append([l])
                else:
                    groups[-1].append(l)
        else:
            per_col = defaultdict(list)                 # stacked sub-rows: columns with the same aligned lines
            for l in lines:
                for j in {col_of(r) for r, _ in l}:
                    per_col[j].append(mid(l[0][0]).y)
            multi = [ys for j, ys in per_col.items() if len(ys) >= 2]
            if (len(multi) >= 2 and len({len(ys) for ys in multi}) == 1 and len(per_col.get(min(spans), [])) <= 1
                    and all(max(v) - min(v) <= 3 for v in zip(*multi))
                    and max(len(ys) for ys in per_col.values()) == len(multi[0])):
                ys = multi[0]
                groups = [[] for _ in ys]
                for l in lines:
                    groups[min(range(len(ys)), key=lambda q: abs(ys[q] - mid(l[0][0]).y))].append(l)
        if not groups:
            out.append(row)
            continue
        changed = True
        for g, grp in enumerate(groups):
            new = [""] * n
            for l in grp:
                for r, t in l:
                    j = col_of(r)
                    new[j] = (new[j] + " " + t).strip()
            if g == 0 and any(marks) and not marks[0] and len(out) > H:
                out[-1] = [(a + " " + b).strip() for a, b in zip(out[-1], new)]     # tail of the row above
            else:
                out.append(new)
    # a heading row followed by rows that use other columns starts a second table
    def used(rs):
        return {j for r in rs for j in range(1, n) if not re.fullmatch(r"[\W_]*", r[j])}
    tables, start = [], 0
    heads = [i for i in range(H, len(out)) if out[i][0] and not any(out[i][1:])]
    for a, b in zip(heads, heads[1:] + [len(out)]):
        prev, nxt = used(out[max(start, H if start == 0 else start + 1):a]), used(out[a + 1:b])
        if prev - nxt and nxt - prev:
            tables.append(out[start:a])
            start = a
    tables.append(out[start:])
    changed = changed or len(tables) > 1
    for t in tables:            # a spanning header repeated over ':' / empty columns: keep it over the values
        h = H if t is tables[0] else 0
        punct = {j for j in range(n) if all(re.fullmatch(r"[\W_]*", r[j]) for r in t[h:])}
        for r in t[:h]:
            for j in punct:
                if r[j] and any(r[k] == r[j] for k in range(n) if k != j):
                    r[j], changed = "", True
    if not changed:
        return None
    md = []
    for t in tables:
        keep = [j for j in range(n) if any(r[j] for r in t)]
        md.append("\n".join(rows_markdown([[r[j] for j in keep] for r in t])))
    return "\n\n".join(md)


# ---- spec sheets: 'Label : value' rows rebuilt from word positions

def text_rows(page):
    """Words grouped into visual rows; each row split into cells at gaps wider than CELL_GAP."""
    rows = defaultdict(list)
    for w in page.get_text("words"):
        rows[round(w[3] / 3)].append(w)
    out = []
    for k in sorted(rows):
        ws, cells = sorted(rows[k], key=lambda w: w[0]), []
        for w in ws:
            if cells and w[0] - cells[-1]["x1"] <= CELL_GAP:
                cells[-1]["text"] += " " + w[4]
                cells[-1]["x1"] = w[2]
            else:
                cells.append({"x0": w[0], "x1": w[2], "text": w[4]})
        out.append({"y0": min(w[1] for w in ws), "y1": max(w[3] for w in ws), "cells": cells})
    return out


def spec_lines(page, skip_words=frozenset()):
    """Two-column spec sheets:  Spring Span : Front - 1450 mm   Front - 1150 mm   (LP | LPT headers above)
    -> 'Spring Span : Front - 1450 mm (LP) | Front - 1150 mm (LPT); ...'. Wrapped labels are joined;
    rows already in a parsed table end the block. Returns (lines, rows used); needs >= 3 'label : value' rows."""
    if page.rotation:
        return [], []
    R = page.rect
    def page_number_row(r):             # '137', 'xii', 'Page 3 of 67' in the header / footer band
        t = " ".join(c["text"] for c in r["cells"]).strip()
        return ((r["y1"] < R.height * BAND or r["y0"] > R.height * (1 - BAND))
                and bool(re.fullmatch(r"[-–\s]*\d{1,4}[-–\s]*", t) or PAGE_OF.search(t)
                         or re.fullmatch(r"[ivxlc]{1,6}", t.lower())))

    rows = [r for r in text_rows(page) if not page_number_row(r)]
    spec = [i for i, r in enumerate(rows) if len(r["cells"]) >= 2 and not r["cells"][0]["text"].startswith(":")
            and r["cells"][1]["text"].startswith(":")]
    if len(spec) < 3:
        return [], []
    label_x = min(rows[i]["cells"][0]["x0"] for i in spec)
    value_x = min(rows[i]["cells"][1]["x0"] for i in spec)
    at_label = lambda cell: abs(cell["x0"] - label_x) <= 8
    in_values = lambda cells: all(x["x0"] >= value_x - 12 for x in cells)
    has_digit = lambda cells: any(re.search(r"\d", x["text"]) for x in cells)

    def is_spec(r):                     # label at the label column, values in the value columns
        c = r["cells"]
        return (len(c) >= 2 and at_label(c[0]) and not c[0]["text"].startswith(":") and in_values(c[1:])
                and (c[1]["text"].startswith(":") or has_digit(c[1:])))

    def is_value_only(r):               # ': value' under a group heading
        return r["cells"][0]["text"].startswith(":") and abs(r["cells"][0]["x0"] - value_x) <= 8

    def is_header(i):                   # column names over the values: LP | LPT, OPTION-I | OPTION-II
        c = rows[i]["cells"]
        return len(c) >= 2 and in_values(c) and not has_digit(c) and i + 1 < len(rows) and is_spec(rows[i + 1])

    def is_group(i):                    # short heading at the label column above a spec / value / header row
        c = rows[i]["cells"]
        return (len(c) == 1 and at_label(c[0]) and len(c[0]["text"].split()) <= 8 and i + 1 < len(rows)
                and (is_spec(rows[i + 1]) or is_value_only(rows[i + 1]) or is_header(i + 1)))

    def in_table(i):                    # this row and the next are already in a parsed table
        return all(share(w := words(" ".join(c["text"] for c in r["cells"])), skip_words) >= 0.8 and w
                   for r in rows[i:i + 2])

    def named(cells):
        vals = [x["text"].lstrip(": ").strip() for x in cells]
        if len(vals) >= 2 and len(header) == len(vals):
            return " | ".join(f"{v} ({h})" for v, h in zip(vals, header))
        return " | ".join(vals)

    start = spec[0]
    while start > 0 and (is_header(start - 1) or is_group(start - 1)):
        start -= 1
    items, used, header, group = [], [], [], ""             # item: [kind, label, values]
    for i in range(start, len(rows)):
        r, c = rows[i], rows[i]["cells"]
        last = items[-1] if items and items[-1][0] == "kv" else None
        if in_table(i):
            break
        if is_spec(r):
            items.append(["kv", c[0]["text"], [named(c[1:])]])
        elif is_header(i):
            header = [x["text"] for x in c]
        elif last and len(c) == 1 and at_label(c[0]) and i > 0 and r["y0"] - rows[i - 1]["y1"] <= 5:
            last[1] += " " + c[0]["text"]                       # label wraps to the next row
        elif is_group(i):
            group, header = c[0]["text"], []
            items.append(["group", group, []])
        elif is_value_only(r) and group:
            items.append(["kv", group, [named(c)]])
        elif last and in_values(c):                             # value continues on the next row
            last[2].append(named(c))
        else:
            break
        used.append(r)
    while items and items[-1][0] == "group":                    # a heading with nothing under it
        items.pop()
        used.pop()
    lines = []
    for kind, label, vals in items:
        text = vals[0] if vals else ""
        for v in vals[1:]:
            text += ("; " if " | " in v or (re.search(r"\d", v) and v[:1].isupper()) else " ") + v
        lines.append(f"**{label}**" if kind == "group" else f"{label} : {text}")
    return lines, used


def apply_spec_rebuild(md, page):
    """Replace Docling's scrambled label/value blocks with the rebuilt rows; a Docling heading equal to a
    rebuilt group heading takes its place in the block."""
    blocks = md.split("\n\n")
    lines, used = spec_lines(page, frozenset(words(" ".join(b for b in blocks if b.lstrip().startswith("|")))))
    if sum(not l.startswith("**") for l in lines) < 3:
        return md, False
    used_words = set(words(" ".join(c["text"] for r in used for c in r["cells"])))
    groups = {norm(l.strip("*")): k for k, l in enumerate(lines) if l.startswith("**")}
    out, at = [], None
    for block in blocks:
        b = block.strip()
        if b.startswith("#") and norm(b.lstrip("#")) in groups:
            lines[groups[norm(b.lstrip("#"))]] = b
        elif not (not b.startswith(("!", "|", "<", "#")) and share(words(b), used_words) >= 0.8):
            out.append(block)
            continue
        at = len(out) if at is None else at
    if at is None:
        return md, False
    out[at:at] = ["\n\n".join(lines)]
    return "\n\n".join(out), True


# ---- markdown per page

def page_markdown(doc, pdf_doc, img_dir, stem, wanted, removed, entry_levels):
    """{pdf_page: markdown} from Docling's items (pictures saved), and {pdf_page: [rects]} of areas whose
    text is not expected in the markdown (pictures, contents tables)."""
    pages, pic_rects, pic_no = defaultdict(list), defaultdict(list), Counter()
    caption_refs = {c.cref for it in list(doc.pictures) + list(doc.tables) for c in it.captions}

    def new_image(pno):
        pic_no[pno] += 1
        return img_dir / f"{stem}-{pno:04d}-{pic_no[pno]:02d}.png"

    for item, _ in doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        pno = item.prov[0].page_no
        if pno not in wanted or item.self_ref in caption_refs:
            continue
        pdf_page = pdf_doc[pno - 1]

        if isinstance(item, PictureItem):
            img = item.get_image(doc)
            if img is None:
                continue
            path, rect = new_image(pno), item_rect(doc, item)
            img.save(path)
            pic_rects[pno].append(rect)
            cap = item.caption_text(doc).strip()
            pages[pno].append(f"![{cap}]({path})" + (f"\n\n*{cap}*" if cap else "") + picture_text(pdf_page, rect, cap))

        elif isinstance(item, TableItem):
            rect = item_rect(doc, item)
            if item.label == DocItemLabel.DOCUMENT_INDEX:               # table of contents
                removed["toc_tables"] += 1
                pic_rects[pno].append(rect)
                continue
            md = item.export_to_markdown(doc=doc).strip()
            rows = table_rows(md.splitlines())
            if is_picture_table(doc, item, pno, pdf_page) and not is_blank_form(rows):
                path = new_image(pno)
                pdf_page.get_pixmap(dpi=IMG_DPI).save(str(path))
                pic_rects[pno].append(pdf_page.rect)
                cells = list(dict.fromkeys(c.text.strip() for c in item.data.table_cells if c.text.strip()))
                cap = re.sub(r"\s+", " ", " ".join(cells)).strip()[:150].replace("[", "(").replace("]", ")")
                pages[pno].append(f"![{cap}]({path})")
                removed["tables_turned_into_pictures"] += 1
                continue
            if ruled := ruled_table(pdf_page, rect, rows):
                md = ruled
                removed["tables_rebuilt_from_ruling_lines"] += 1
            elif boxed := box_diagram(pdf_page, rect, doc, item):
                md = boxed
                removed["tables_read_as_drawn_boxes"] += 1
            elif fixed := repair_table(pdf_page, rect, doc, item):
                md = fixed
                removed["tables_rows_reread_from_text_lines"] += 1
            cap = item.caption_text(doc).strip()
            if cap and norm(md) == norm(cap):                           # only its caption: the table is an image
                md = ""
            if md or cap:
                pages[pno].append((f"**{cap}**\n\n" if cap else "") + md)

        elif isinstance(item, TitleItem):
            pages[pno].append(f"# {item.text.strip()}")
        elif isinstance(item, SectionHeaderItem):
            lvl = heading_level(item.text.strip(), item.level, entry_levels)
            pages[pno].append(f"{'#' * min(6, lvl + 1)} {item.text.strip()}")
        elif isinstance(item, ListItem):
            if item.text.strip():
                pages[pno].append(list_line(item))
        elif isinstance(item, TextItem) and item.label not in SKIP_LABELS and item.text.strip():
            text = item.text.strip()
            pages[pno].append(f"*{text}*" if item.label == DocItemLabel.CAPTION else text)

    return {p: "\n\n".join(pages.get(p, [])) for p in sorted(wanted)}, pic_rects


def run(pdf, out_root, pages_spec, min_img, ocr_mode):
    out_dir = out_root / "docling" / pdf.stem
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as d:
        n = d.page_count
        page_ids = sorted({p for part in pages_spec.split(",") for a, _, b in [part.partition("-")]
                           for p in range(int(a) - 1, int(b or a)) if 0 <= p < n}) if pages_spec else list(range(n))
        ocr = ocr_mode == "on" or (ocr_mode == "auto" and
                                   sum(1 for i in page_ids if len(d[i].get_text().strip()) < 30) >= 0.10 * len(page_ids))
    meta = read_metadata(pdf, page_ids)
    print(f"Sections: {len(meta['entries'])} from {meta['section_source']}; "
          f"header/footer lines: {sorted(meta['furniture'])}\nOCR: {'on' if ocr else 'off'}")

    t0 = time.perf_counter()
    doc = convert(pdf, page_ids, ocr)
    t1 = time.perf_counter()

    removed, recovered, records = Counter(), {}, []
    entry_levels = {norm(e["title"]): e["level"] for e in meta["entries"]}
    with pymupdf.open(pdf) as pdf_doc:
        raw, pic_rects = page_markdown(doc, pdf_doc, img_dir, pdf.stem, {i + 1 for i in page_ids}, removed,
                                       entry_levels)
        for pno in sorted(raw):
            md, fix = raw[pno], None
            if not ocr:                                 # Docling dropped text? (needs a text layer)
                md, n_rec = recover_missing_text(md, pdf_doc[pno - 1], pic_rects.get(pno, []))
                if n_rec:
                    recovered[pno], fix = n_rec, "recovered_text"
            md = pair_label_values(dedupe_table_cells(md))
            if any(b.strip().startswith(":") for b in md.split("\n\n")) or "orphan_values" in detect_flags(md):
                md2, ok = apply_spec_rebuild(md, pdf_doc[pno - 1])
                if ok and problem_score(md2) <= problem_score(md):
                    md, fix = md2, "label_value_rows_rebuilt"
                    removed["label_value_pages_rebuilt"] += 1
            rec = page_meta(meta, pno)
            md = clean_page(md, out_dir, rec, meta["furniture"], min_img, removed)
            rec.update(flags=detect_flags(md), fix=fix, empty=not md, markdown=md)
            records.append(rec)

    write_outputs(out_dir, pdf, records, meta, removed,
                  {"parse_seconds": round(t1 - t0, 1), "ocr": ocr, "fix_seconds": round(time.perf_counter() - t1, 1),
                   "words_recovered_per_page": recovered, "note": "parse_seconds includes Docling model loading"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=Path("parsed"))
    ap.add_argument("--pages", help="1-based PDF pages, e.g. '135-147' (Docling converts the min-max range)")
    ap.add_argument("--min-img", type=int, default=60, help="drop images smaller than this (px) on either side")
    ap.add_argument("--ocr", choices=["auto", "on", "off"], default="auto",
                    help="auto (default): OCR only if the PDF has no usable text layer")
    args = ap.parse_args()
    run(args.pdf, args.out, args.pages, args.min_img, args.ocr)


if __name__ == "__main__":
    main()