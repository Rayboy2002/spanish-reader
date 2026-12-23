"""Import a scanned (OCR) epub into LUTE as clean reading text.

Built for Internet-Archive-style scans (one HTML file per printed page, editor's
footnotes appended to each page, superscript note markers OCR'd as ? ! ” % or digits),
e.g. the Cátedra edition of Pedro Páramo. It:
  * keeps only the page range you choose (skip introductions/appendices),
  * cuts each page's footnote block (a note "lemma: definition" whose lemma appears
    in that page's body right before a stray marker),
  * removes the stray markers (a ? / ! / ” without its opening ¿ / ¡ / “, digits glued to words),
  * rejoins sentences split across pages and restores dialogue paragraphs ("—", "»—"),
  * saves the footnotes as JSON (useful as a glossary / evaluation key).

  .venv/bin/python tools/import_scanned_epub.py BOOK.epub --first page_102.html --last page_215.html \\
      --title "Pedro Páramo" --notes-out data/books/pedro_paramo.notes.json [--import] [--dry-run]

The epub is read as data only (zip + HTML parsing).
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
MARKS = "?!”\"%*'"
WORD = "a-záéíóúñüA-ZÁÉÍÓÚÑÜ"


class _Text(HTMLParser):
    BLOCK = {"p", "div", "h1", "h2", "h3", "h4", "br", "li", "section", "blockquote"}

    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "title", "head"):
            self.skip += 1
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "title", "head"):
            self.skip -= 1
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, d):
        if not self.skip:
            self.out.append(d)


def read_pages(epub: str) -> list[tuple[str, str]]:
    z = zipfile.ZipFile(epub)
    opf_path = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile").get("full-path")
    opf = ET.fromstring(z.read(opf_path))
    base = posixpath.dirname(opf_path)
    manifest = {it.get("id"): it.get("href") for it in opf.find("{*}manifest")}
    out = []
    for item in opf.find("{*}spine"):
        href = manifest.get(item.get("idref"))
        if not href:
            continue
        p = _Text()
        p.feed(z.read(posixpath.join(base, href)).decode("utf-8", "replace"))
        text = re.sub(r"[ \t\u00a0]+", " ", "".join(p.out))
        out.append((href, re.sub(r"\s*\n\s*", " ", text).strip()))
    return out


# --------------------------------------------------------------------------- clean (non-scanned) epubs

class _Blocks(HTMLParser):
    """Paragraph-level text blocks of a publisher epub; drops note references (<sup>…</sup>,
    links into a notes file) so '[1]' markers don't end up in the reading text."""
    BLOCK = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "div"}

    def __init__(self):
        super().__init__()
        self.blocks, self.cur, self.skip, self.stack = [], [], 0, []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href") or ""
        if tag in ("script", "style", "title", "head") or tag == "sup" or \
                (tag == "a" and re.search(r"nota|note|fn\d|#n?t?\d", href, re.I)):
            self.skip += 1
            self.stack.append(tag)
            return
        if tag in self.BLOCK:
            self._flush()
        elif tag == "br":
            self.cur.append(" ")

    def handle_endtag(self, tag):
        if self.stack and tag == self.stack[-1]:
            self.stack.pop()
            self.skip -= 1
            return
        if tag in self.BLOCK:
            self._flush()

    def handle_data(self, d):
        if not self.skip:
            self.cur.append(d)

    def _flush(self):
        t = re.sub(r"\s+", " ", "".join(self.cur).replace("\u00a0", " ")).strip()
        if t:
            self.blocks.append(t)
        self.cur = []

    def close(self):
        super().close()
        self._flush()


def convert_plain(epub: str, first: str, last: str) -> tuple[str, dict]:
    """Text of spine items first..last of a publisher epub, one paragraph per block."""
    z = zipfile.ZipFile(epub)
    opf_path = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile").get("full-path")
    opf = ET.fromstring(z.read(opf_path))
    base = posixpath.dirname(opf_path)
    manifest = {it.get("id"): it.get("href") for it in opf.find("{*}manifest")}
    spine = [manifest[i.get("idref")] for i in opf.find("{*}spine") if i.get("idref") in manifest]
    i0, i1 = spine.index(first), spine.index(last)
    blocks = []
    for href in spine[i0:i1 + 1]:
        p = _Blocks()
        p.feed(z.read(posixpath.join(base, href)).decode("utf-8", "replace"))
        p.close()
        blocks += p.blocks
    text = "\n\n".join(blocks)
    return text, {"spine_items": i1 - i0 + 1, "paragraphs": len(blocks), "words": len(text.split()),
                  "note_markers_left": len(re.findall(r"\[\d{1,3}\]", text))}


# --------------------------------------------------------------------------- footnotes

# A note: optional number/marker (OCR'd as digits, %, a letter glued to the previous word,
# or "a:"), a lemma of 1-9 words, optional "(etymology)", then ": definition".
_NOTE_START = re.compile(
    rf"(?:(?<=\s)|^|(?<=[a-záéíóúñü]))((?:\d{{1,3}}|%|[A-Z]|[a-z]:)\s+)?"
    rf"([{WORD}][{WORD}\s,'-]{{0,70}}?)\s*(\([^)]{{0,80}}\))?:\s")
_FOLD = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU")


def _fold(s: str) -> str:
    return s.lower().translate(_FOLD)


def _lemma_words(lemma: str) -> list[str]:
    return re.findall(rf"[{WORD}]+", re.sub(r"\(.*?\)", " ", lemma))


def _stray_marked_words(body: str) -> set[str]:
    """Words immediately followed by an OCR'd footnote marker (unmatched ? ! ”, digits, %, *)."""
    marked, open_q, open_e, open_d = set(), 0, 0, 0
    for m in re.finditer(rf"([{WORD}]+)(\d{{1,3}}\b|['’]?[%*$£]+(?=[\s,.;:»?!”]|$))|[¿¡“?!”]|[.…](?= )", body):
        tok = m.group(0)
        if m.group(1):
            marked.add(_fold(m.group(1)))
            continue
        if tok == "¿":
            open_q += 1
        elif tok == "¡":
            open_e += 1
        elif tok == "“":
            open_d += 1
        elif tok in "?!”":
            counter = {"?": "q", "!": "e", "”": "d"}[tok]
            n = {"q": open_q, "e": open_e, "d": open_d}[counter]
            if n:
                if counter == "q":
                    open_q -= 1
                elif counter == "e":
                    open_e -= 1
                else:
                    open_d -= 1
            else:
                w = re.search(rf"([{WORD}]+)\s*$", body[: m.start()])
                if w:
                    marked.add(_fold(w.group(1)))
        else:                                   # sentence end resets unmatched openers
            open_q = open_e = 0
    return marked


def _stem_seen(lemma: str, body: str) -> bool:
    words = [w for w in _lemma_words(lemma) if len(w) >= 4] or _lemma_words(lemma)
    fb = _fold(body)
    return any(re.search(rf"\b{re.escape(_fold(w)[:5])}", fb) for w in words[:2])


def _tail_note_cut(text: str) -> int | None:
    """A note block left at the end of a page: 'NN …' in the last part of the page, with
    no dialogue after it, that either starts as 'lemma: …' or ends with the editor's
    citation '(EJR)'. Stray markers before prose ('3 «… Tenía sangre…') fail these tests."""
    n = len(text)
    for m in re.finditer(r"(?<=\s)(\d{1,3})%?\s+(?=\S)", text):
        p, rest = m.start(), text[m.start():]
        # dialogue after the cut means prose; a note may quote a line as its lemma ("—Me iré…: alusión")
        if p < n * 0.45 or len(rest) > 800 or re.search(r"—(?![^:.—]{1,60}:\s)", rest):
            continue
        head = text[m.end(): m.end() + 60]
        if (re.match(r"[^:.]{1,45}:\s", head) or re.search(r"\([A-Z]{2,4}\)\.?\s*$", rest)
                or "náhuatl" in rest):
            return p
    return None


def split_notes(text: str) -> tuple[str, str]:
    """(body, notes). Notes start at the first 'lemma: …' backed by evidence in the body
    (the lemma is followed by a stray marker there, or the note is numbered and the
    lemma's stem occurs in the body), or at a note block left at the end of the page."""
    text = re.sub(r"\s+\d{1,3}\s*$", "", text)          # trailing page number
    body, notes = _split_by_lemma(text)
    tail = _tail_note_cut(text)
    if tail is not None and tail < len(body):
        return text[:tail].rstrip(), text[tail:].strip()
    return body, notes


def _split_by_lemma(text: str) -> tuple[str, str]:
    for m in _NOTE_START.finditer(text):
        prefix, lemma = m.group(1), m.group(2).strip()
        words = _lemma_words(lemma)
        if not words or len(words) > 9:
            continue
        before = text[: m.start()]
        if not before.strip():
            continue
        glued = bool(prefix) and m.start() > 0 and text[m.start() - 1].isalpha()
        if prefix and re.fullmatch(r"[A-Z]\s+", prefix):
            # an OCR'd marker letter is glued to the previous word ("darM tiliche:");
            # a spaced single capital is usually a word (Y, O, A) or an initial
            if not glued or prefix[0] in "AEIOUY":
                prefix = None
        elif glued and not re.fullmatch(r"\d{1,3}\s+", prefix or ""):
            continue                           # glued note numbers are fine: "Solamen35 arrayán:"
        marked = bool({_fold(words[0]), _fold(words[-1])} & _stray_marked_words(before))
        numbered = bool(prefix) and not prefix.strip().endswith(":")
        if marked or (numbered and _stem_seen(lemma, before)):
            cut = m.start()
            # a note whose marker was lost may sit just before: "… 3 pajuelazo: …"
            prev = list(re.finditer(r"(?:(?<=\s)|^)(?:\d{1,3}|%)\s+[^:]{1,60}:\s", text[max(0, cut - 400):cut]))
            if prev:
                cut = max(0, cut - 400) + prev[0].start()
            return text[:cut].rstrip(), text[cut:].strip()
    # fallback: a numbered "NN lemma: " in the last part of the page never occurs in prose
    start = int(len(text) * 0.55)
    m = re.compile(r"(?:(?<=\s)(?:\d{1,3}|%)|(?<=[a-záéíóúñü])[B-DF-HJ-NP-TV-XZ])\s+[a-záéíóúñü][^:.]{0,45}:\s").search(text, start)
    if m:
        return text[: m.start()].rstrip(), text[m.start():].strip()
    return text, ""


def parse_notes(notes: str, page: str) -> list[dict]:
    parts = re.split(rf"(?:(?<=\s)|^)(?:\d{{1,3}}|%|[a-z]:)\s+(?=[{WORD}][^:]{{0,70}}:\s)", notes)
    out = []
    for part in parts:
        m = re.match(rf"\s*([{WORD}][{WORD}\s,'-]{{0,70}}?)\s*(\([^)]*\))?:\s+(.+)", part.strip(), re.S)
        if m and len(m.group(1).split()) <= 9:
            out.append({"lemma": m.group(1).strip(), "etym": (m.group(2) or "").strip("() "),
                        "definition": m.group(3).strip(), "page": page})
    return out


# --------------------------------------------------------------------------- note refinement

def _ftoks(s: str) -> list[str]:
    return re.findall(r"[a-zñ0-9]+", _fold(s))


def _stem(w: str) -> str:
    """Matching stem: infinitives lose their ending (enchinarse -> enchin, aluzar -> aluz),
    other words their last two letters."""
    m = re.match(r"(.{3,}?)(?:arse|erse|irse|ar|er|ir)$", w)
    if m and len(w) > 5:
        return m.group(1)
    return w[: max(4, len(w) - 2)] if len(w) > 4 else w


def _in_body(word: str, body_toks: list[str]) -> bool:
    st = _stem(_fold(word))
    return any(t.startswith(st) for t in body_toks)


def refine_notes(notes: list[dict], bodies: dict[str, str], text: str) -> list[dict]:
    """Make the notes matchable: drop marker letters from lemmas, split notes that swallowed
    the next one ("… maleta. Esculcar: registrar …"), repair OCR'd lemmas against the words
    on their page (gjuarear -> ajuarear, horlote -> borlote), and record where the noted word
    occurs (a few folded words around it) and how often its stem occurs in the book."""
    import difflib

    hrefs = list(bodies)
    book_toks = _ftoks(text)
    page_toks = {h: _ftoks(clean_markers(b)) for h, b in bodies.items()}

    def near_toks(href: str) -> list[str]:
        i = hrefs.index(href) if href in hrefs else 0
        out = []
        for h in hrefs[max(0, i - 1): i + 2]:
            out += page_toks[h]
        return out

    split = []
    sub = re.compile(rf"(?:(?<=[.;])\s+|\s+(?:\d{{1,3}}%?|%)\s+)([{WORD}][a-záéíóúñü]+(?:\s[a-záéíóúñü]+){{0,3}})"
                     rf"(\s*\([^)]*\))?:\s")
    for n in notes:
        n = dict(n)
        n["lemma"] = re.sub(r"^(?:[A-Z]|\d{1,3}%?|%|[a-z]:)\s+(?=\S)", "", n["lemma"]).strip(" ,")
        n["lemma"] = re.sub(r"(?<=[gG])(?:ú|ii)(?=[eéií])", "ü", n["lemma"])
        toks = near_toks(n["page"])
        d = n["definition"]
        cuts = [m for m in sub.finditer(d) if _in_body(m.group(1).split()[0], toks)]
        if cuts:
            n["definition"] = d[: cuts[0].start()].strip(" ;.") + "."
            split.append(n)
            for j, m in enumerate(cuts):
                end = cuts[j + 1].start() if j + 1 < len(cuts) else len(d)
                split.append({"lemma": m.group(1).strip(), "etym": (m.group(2) or "").strip(" ()"),
                              "definition": d[m.end(): end].strip(" ;"), "page": n["page"]})
        else:
            split.append(n)

    out = []
    for n in split:
        toks = near_toks(n["page"])
        words = _ftoks(n["lemma"])
        if len(words) == 1 and not _in_body(words[0], toks):
            cands = {t for t in toks if len(t) >= 3}
            best = max(cands, key=lambda t: difflib.SequenceMatcher(None, words[0], t).ratio(), default=None)
            if best and difflib.SequenceMatcher(None, words[0], best).ratio() >= 0.65 \
                    and abs(len(best) - len(words[0])) <= 3:
                n["lemma_ocr"], n["lemma"] = n["lemma"], best
                words = [best]
        # where the editor attached the note: the first occurrence near its page
        st = [_stem(w) for w in words]
        window, freq = [], 0
        for i in range(len(toks)):
            if all(i + k < len(toks) and toks[i + k].startswith(st[k]) for k in range(len(st))):
                window = toks[max(0, i - 5): i + len(st) + 5]
                break
        if len(st) == 1:
            freq = sum(1 for t in book_toks if t.startswith(st[0]))
        else:
            freq = sum(1 for i in range(len(book_toks))
                       if all(i + k < len(book_toks) and book_toks[i + k].startswith(st[k]) for k in range(len(st))))
        n.update({"tokens": words, "window": window, "freq": freq,
                  "id": f"{'_'.join(words)[:40]}@{n['page'].replace('.html', '')}"})
        if n["lemma"] and n["definition"]:
            out.append(n)
    return out


# --------------------------------------------------------------------------- cleanup

def clean_markers(text: str) -> str:
    """Drop OCR'd footnote markers: unmatched ? ! ”, digits/%/*/$ glued to words, etc."""
    text = re.sub(r"—\+", "—", text)                       # "—+Es el caballo" -> "—Es el caballo"
    text = re.sub(r"(?<![\wáéíóúñü])i(?=[A-ZÁÉÍÓÚÑ])", "¡", text)  # OCR'd ¡: "iVaya!" -> "¡Vaya!"
    text = re.sub(r"(?<=[gG])(?:ú|ii)(?=[eéií])", "ü", text)          # OCR'd ü: "gúerito", "giiero" -> "güerito"
    text = re.sub(r"(?:(?<=\s)|^)=[E£]\s+", "—", text)     # "=E No me oyes" -> "—No me oyes"
    # "carrilleras%, Eran" : marker + period read as "%," before a new sentence
    text = re.sub(rf"(?<=[{WORD}])['’]?[*%$£]+,(?=\s+[«¿¡—A-ZÁÉÍÓÚÑ])", ".", text)
    text = re.sub(rf"(?<=[{WORD}»”])['’]?[*%$£]+(?=[\s,.;:?!»”]|$)", "", text)
    text = re.sub(r"(?<=\s)\d{1,2}%(?=\s)", "", text)       # "ramito 2% de romero"
    # a lone marker number between sentences: "¿Lo oyes más claro? 3 «…", "el codo. 73. Mientras"
    text = re.sub(r"(?<=[.?!»”])\s+\d{1,3}\.?(?=\s+[«“¿¡—A-ZÁÉÍÓÚÑ])", "", text)
    text = re.sub(rf"(?<=[{WORD}])\d{{1,3}}\b", "", text)
    out, open_q, open_e, open_d = [], 0, 0, 0
    skip_to = -1

    def stray_then_period(i: int) -> int:
        """'chuparrosas?, Era' / 'carrilleras!%, Eran': marker + period read as '?,' -> '.'"""
        j = i + 1
        while j < len(text) and text[j] in "%*$£'’!?":
            j += 1
        if text[j: j + 1] == "," and re.match(r"\s+[«¿¡—A-ZÁÉÍÓÚÑ]", text[j + 1: j + 4]):
            return j
        return -1

    for i, ch in enumerate(text):
        if i <= skip_to:
            continue
        if ch == "¿":
            open_q += 1
        elif ch == "¡":
            open_e += 1
        elif ch == "“":
            open_d += 1
        elif ch in "?!" and not (open_q if ch == "?" else open_e):
            j = stray_then_period(i)            # stray marker
            if j >= 0:
                out.append(".")
                skip_to = j
            continue
        elif ch == "?":
            open_q -= 1
        elif ch == "!":
            open_e -= 1
        elif ch == "”":
            if open_d:
                open_d -= 1
            else:
                continue
        elif ch in ".…" and i + 1 < len(text) and text[i + 1] == " ":
            open_q = open_e = 0                 # unmatched openers don't leak past a sentence
        out.append(ch)
    text = "".join(out)
    # markers glued after a genuine ? or !: "¿… llorar?%, ¿Te acuerdas" -> "llorar? ¿Te acuerdas"
    text = re.sub(r"([?!])['’]?[%*$£]+,?(?=\s)", r"\1", text)
    # second pass: "Tiliches!*" -> (stray ! dropped above) "Tiliches*" -> "Tiliches"
    text = re.sub(rf"(?<=[{WORD}»”])['’]?[*%$£]+(?=[\s,.;:?!»”]|$)", "", text)
    # straight quotes glued to a word are OCR'd markers in an edition that quotes with «» and “”
    text = re.sub(rf"(?<=[{WORD}])[\"']+(?=[\s,.;:])", "", text)
    return re.sub(r" {2,}", " ", re.sub(r"\s+([,.;:])", r"\1", text))


def fix_ocr_digits(text: str) -> tuple[str, list[tuple[str, str]]]:
    """'zop1lote' -> 'zopilote', '1e' -> 'le', '1ba' -> 'iba': try 1->i/l, 0->o and keep the
    variant the macOS Oxford dictionary knows (skipped if the bridge isn't importable)."""
    try:
        sys.path.insert(0, str(ROOT))
        from bridge import oxford
    except Exception:
        return text, []
    fixes = []

    def repl(m):
        tok = m.group(0)
        cands = {tok.replace("1", a).replace("0", "o") for a in ("i", "l")}
        for c in sorted(cands, key=lambda c: c.count("l")):   # prefer i
            if oxford._spanish_entries(c.lower()) or oxford._larousse_entries(c.lower()):
                fixes.append((tok, c))
                return c
        return tok
    return re.sub(rf"(?<![\d])[{WORD}]*[10][{WORD}10]*(?<=[{WORD}10])(?![\d])", lambda m: repl(m)
                  if re.search(rf"[{WORD}]", m.group(0)) else m.group(0), text), fixes


def _known(word: str) -> bool:
    try:
        sys.path.insert(0, str(ROOT))
        from bridge import oxford
    except Exception:
        return False
    w = word.lower()
    return bool(oxford._spanish_entries(w) or oxford._larousse_entries(w))


def _join_pages(bodies: list[str]) -> str:
    """Join page bodies; re-glue a word split across pages without its hyphen
    ('Solamen' + 'te lo sentí' -> 'Solamente lo sentí') when only the joined form is a word."""
    out = bodies[0] if bodies else ""
    for b in bodies[1:]:
        a = re.search(rf"([{WORD}]+)$", out)
        c = re.match(rf"([a-záéíóúñü]+)", b)
        if a and c and not _known(a.group(1)) and _known(a.group(1) + c.group(1)):
            out += b
        else:
            out += " " + b
    return out


def restore_paragraphs(text: str, max_words: int = 140) -> str:
    # dialogue turns: "… usted? —Comala, señor." ; nested narration: "… bondad. »—Falló"
    text = re.sub(r"(?<=[.?!…»”:])\s+(?=—[¿¡«A-ZÁÉÍÓÚÑ])", "\n\n", text)
    text = re.sub(r"(?<=[.?!…”])\s+(?=»(?:—|[¿¡A-ZÁÉÍÓÚÑ]))", "\n\n", text)
    paras = []
    for p in text.split("\n\n"):
        words, cur = p.split(" "), []
        for w in words:                          # very long narrative blocks: break after a sentence
            cur.append(w)
            if len(cur) >= max_words and re.search(r"[.?!…»]$", w):
                paras.append(" ".join(cur))
                cur = []
        if cur:
            paras.append(" ".join(cur))
    return "\n\n".join(x.strip() for x in paras if x.strip())


def convert(epub: str, first: str, last: str) -> tuple[str, list[dict], dict]:
    pages = read_pages(epub)
    hrefs = [h for h, _ in pages]
    i0, i1 = hrefs.index(first), hrefs.index(last)
    bodies, notes, stats = [], [], {"pages": 0, "pages_with_notes": 0}
    page_bodies: dict[str, str] = {}
    for href, text in pages[i0:i1 + 1]:
        body, note_text = split_notes(text)
        stats["pages"] += 1
        if note_text:
            stats["pages_with_notes"] += 1
            notes += parse_notes(note_text, href)
        bodies.append(body)
        page_bodies[href] = body
    joined = _join_pages([b for b in bodies if b])
    raw_q = joined.count("?") - joined.count("¿")
    text, fixes = fix_ocr_digits(clean_markers(joined))
    text = restore_paragraphs(text)
    notes = refine_notes(notes, page_bodies, text)
    stats["ocr_digit_fixes"] = fixes[:20]
    stats.update({"notes": len(notes), "words": len(text.split()), "paragraphs": text.count("\n\n") + 1,
                  "surplus_question_marks_before": raw_q,
                  "surplus_question_marks_after": text.count("?") - text.count("¿")})
    return text, notes, stats


def import_into_lute(title: str, text: str, source: str, replace: bool = False,
                     tag: str = "scan-import", split_by: str = "paragraphs") -> int:
    """Add the book to LUTE. With replace, only a book this tool created from the same epub
    (BkSourceURI = scan-import:<epub name>) is replaced; other books with the same title,
    e.g. one you imported yourself, are never touched."""
    sys.path.insert(0, str(ROOT))
    from lute.app_factory import create_app
    from lute.book.model import Book, Repository
    from lute.db import db
    from lute.models.book import Book as DBBook
    from lute.models.repositories import LanguageRepository

    marker = f"{tag}:{source}"
    app = create_app(str(ROOT / "lute_config.yml"), output_func=lambda s: None)
    with app.app_context():
        lang = LanguageRepository(db.session).find_by_name("Spanish")
        repo = Repository(db.session)
        same_title = db.session.query(DBBook).filter(DBBook.title == title, DBBook.language_id == lang.id).all()
        mine = [b for b in same_title if (b.source_uri or "") == marker]
        others = [b for b in same_title if b not in mine]
        if others:
            print(f"Note: {len(others)} other book(s) titled '{title}' exist (ids {[b.id for b in others]}); "
                  "they are left untouched.")
        if mine and not replace:
            print(f"'{title}' from this epub already exists (id {mine[0].id}); use --replace to re-import.")
            return mine[0].id
        for b in mine:
            # terms/statuses are stored per language, not per book, so nothing you learned is lost
            repo.delete(repo.load(b.id))
            repo.commit()
            print(f"Replaced the previous import (id {b.id}).")
        b = Book()
        b.language_id, b.title, b.text, b.source_uri = lang.id, title, text, marker
        b.threshold_page_tokens, b.split_by = 250, split_by
        dbbook = repo.add(b)
        repo.commit()
        return dbbook.id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("epub")
    ap.add_argument("--first", required=True, help="first spine file of the text, e.g. page_102.html")
    ap.add_argument("--last", required=True, help="last spine file of the text")
    ap.add_argument("--title", required=True)
    ap.add_argument("--notes-out")
    ap.add_argument("--text-out")
    ap.add_argument("--import", dest="do_import", action="store_true", help="add the book to LUTE")
    ap.add_argument("--replace", action="store_true", help="with --import: replace a book with the same title")
    ap.add_argument("--plain", action="store_true",
                    help="a publisher (non-scanned) epub: keep paragraphs, drop note markers, no footnote parsing")
    args = ap.parse_args()

    if args.plain:
        text, stats = convert_plain(args.epub, args.first, args.last)
        print(json.dumps(stats, ensure_ascii=False))
        if args.text_out:
            Path(args.text_out).write_text(text)
        if args.do_import:
            book_id = import_into_lute(args.title, text, Path(args.epub).name, args.replace,
                                       tag="epub-import", split_by="sentences")
            print(f"LUTE book id {book_id}: http://localhost:5001/read/{book_id}")
        return

    text, notes, stats = convert(args.epub, args.first, args.last)
    print(json.dumps(stats, ensure_ascii=False))
    if args.notes_out:
        Path(args.notes_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.notes_out).write_text(json.dumps(notes, ensure_ascii=False, indent=1))
        print(f"wrote {len(notes)} notes -> {args.notes_out}")
    if args.text_out:
        Path(args.text_out).write_text(text)
    if args.do_import:
        book_id = import_into_lute(args.title, text, Path(args.epub).name, args.replace)
        print(f"LUTE book id {book_id}: http://localhost:5001/read/{book_id}")


if __name__ == "__main__":
    main()
