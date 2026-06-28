#!/usr/bin/env python3
"""Stage 0: Parse all 14 raw sources into unified JSONL."""

import json, re, sys, zipfile
from pathlib import Path
from bs4 import BeautifulSoup
import pdfplumber

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent.parent
DATASETS = ROOT / "datasets"
SEFARIA  = DATASETS / "sefaria_output"
OUTPUT   = ROOT / "data" / "parsed"
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── Book sets ─────────────────────────────────────────────────────────────────
NT_BOOKS = {
    'MAT','MRK','LUK','JHN','ACT','ROM','1CO','2CO','GAL','EPH','PHP','COL',
    '1TH','2TH','1TI','2TI','TIT','PHM','HEB','JAS','1PE','2PE','1JN','2JN',
    '3JN','JUD','REV',
}
# Books present in Brenton Septuagint that are EXCLUSIVELY deuterocanonical
# (not present in any form in the Tanakh).
# Excluded: DAG (Greek Daniel — core content duplicates Tanakh Daniel),
#           ESG (Greek Esther — core content duplicates Tanakh Esther),
#           1ES (1 Esdras — largely duplicates Ezra/Nehemiah).
# BEL and SUS are kept: they are the exclusively Greek additions to Daniel
# (chapters 13-14) not found in the Hebrew canon.
DEUT_BOOKS = {
    'TOB','JDT','1MA','2MA','WIS','SIR','BAR',   # Catholic Deuterocanon
    '3MA','4MA','BEL','SUS','LJE','MAN',          # Orthodox extras (exclusive)
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def clean(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()

def is_arabic(text: str) -> bool:
    arabic = sum(1 for c in text if '؀' <= c <= 'ۿ')
    return arabic > len(text) * 0.3

def save(rows: list, name: str) -> list:
    out = OUTPUT / f"{name}.jsonl"
    with open(out, 'w', encoding='utf-8') as f:
        for p in rows:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(f"  {len(rows):>6}  {name}")
    return rows

def p(text, source, tradition, branch, category, book, ref, sub_tag=None):
    return {
        "text":      clean(text),
        "source":    source,
        "tradition": tradition,
        "branch":    branch,
        "category":  category,
        "book":      book,
        "ref":       ref,
        "sub_tag":   sub_tag,
    }

# ── Shared Bible-zip parser ───────────────────────────────────────────────────
def _parse_bible_zip(zip_path, prefix, book_filter, sub_tag):
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            m = re.search(rf'{re.escape(prefix)}_\d+_([A-Z0-9]+)_(\d+)_read\.txt', name)
            if not m or m.group(1) not in book_filter:
                continue
            book_code, chapter = m.group(1), int(m.group(2))
            with z.open(name) as f:
                lines = f.read().decode('utf-8-sig', errors='replace').splitlines()
            book_name, headers, verse_lines = book_code, 0, []
            for line in lines:
                s = line.strip()
                if not s:
                    continue
                if headers == 0:
                    book_name = s.rstrip('.')
                    headers += 1
                elif headers == 1:
                    headers += 1          # "Chapter N." line
                else:
                    verse_lines.append(s)
            for v, text in enumerate(verse_lines, 1):
                rows.append(p(
                    text, "Bible", "Christianity", None, "primary",
                    book_name, f"{book_name} {chapter}:{v}", sub_tag,
                ))
    return rows

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Quran
# ═══════════════════════════════════════════════════════════════════════════════
def parse_quran():
    rows = []
    with open(DATASETS / "en.pickthall.txt", encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('|', 2)
            if len(parts) != 3:
                continue
            surah, verse, text = parts
            rows.append(p(
                text, "Quran", "Islam", None, "primary",
                f"Surah {surah}", f"Quran {surah}:{verse}",
            ))
    return save(rows, "quran")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. Bible – New Testament (NET Bible)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_net_bible():
    rows = _parse_bible_zip(
        DATASETS / "engnet_readaloud.zip",
        "engnet", NT_BOOKS, "new_testament",
    )
    return save(rows, "bible_nt")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Bible – Deuterocanon + Orthodox extras (Brenton Septuagint)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_brenton():
    rows = _parse_bible_zip(
        DATASETS / "eng-Brenton_readaloud.zip",
        "eng-Brenton", DEUT_BOOKS, "deuterocanon",
    )
    return save(rows, "bible_deuterocanon")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Tanakh  (Sefaria JSONL – already structured)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_tanakh():
    mishnah_names = (
        set(f.name for f in SEFARIA.glob("mishnah_*.jsonl")) | {"pirkei_avot.jsonl"}
    )
    rows = []
    for fpath in sorted(SEFARIA.glob("*.jsonl")):
        if fpath.name in mishnah_names:
            continue
        with open(fpath, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if not d.get("text", "").strip():
                    continue
                rows.append(p(
                    d["text"], "Tanakh", "Judaism", None, "primary",
                    d.get("book"), d.get("ref", ""),
                ))
    return save(rows, "tanakh")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Mishnah  (Sefaria JSONL – already structured)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_mishnah():
    rows = []
    for fpath in sorted(SEFARIA.glob("mishnah_*.jsonl")):
        with open(fpath, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if not d.get("text", "").strip():
                    continue
                rows.append(p(
                    d["text"], "Mishnah", "Judaism", None, "secondary",
                    d.get("book") or d.get("tractate"), d.get("ref", ""),
                ))
    avot = SEFARIA / "pirkei_avot.jsonl"
    if avot.exists():
        with open(avot, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if not d.get("text", "").strip():
                    continue
                rows.append(p(
                    d["text"], "Mishnah", "Judaism", None, "secondary",
                    "Pirkei Avot", d.get("ref", ""), sub_tag="pirkei_avot",
                ))
    return save(rows, "mishnah")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. Bhagavad Gita  (Gutenberg plain text – Sir Edwin Arnold)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_bhagavad_gita():
    ROMAN = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}

    def from_roman(s):
        r, prev = 0, 0
        for c in reversed(s.upper()):
            v = ROMAN.get(c, 0)
            r += v if v >= prev else -v
            prev = v
        return r

    with open(DATASETS / "bhagavad-gita.txt", encoding='utf-8-sig', errors='replace') as f:
        content = f.read()
    start = content.find('CHAPTER I\n')
    end   = content.find('*** END OF THE PROJECT GUTENBERG')
    content = content[start if start != -1 else 0 : end if end != -1 else len(content)]

    chapter_re = re.compile(r'^CHAPTER ([IVXLCDM]+)\s*$', re.MULTILINE)
    chapters   = list(chapter_re.finditer(content))
    # Speaker labels like "Krishna:", "Arjuna:", "Sanjaya:"
    speaker_re = re.compile(r'^[A-Z][a-z]+(?:\s[A-Z][a-z]+)*:\s*', re.MULTILINE)

    rows = []
    for i, m in enumerate(chapters):
        ch_num  = from_roman(m.group(1))
        ch_end  = chapters[i + 1].start() if i + 1 < len(chapters) else len(content)
        stanzas = re.split(r'\n\s*\n', content[m.end():ch_end].strip())
        v = 0
        for stanza in stanzas:
            lines = [l.strip() for l in stanza.splitlines() if l.strip()]
            if not lines:
                continue
            text = ' '.join(lines)
            # Skip speaker-only lines
            if re.fullmatch(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)*:', text):
                continue
            # Remove leading speaker label if present
            text = re.sub(r'^[A-Z][a-z]+(?:\s[A-Z][a-z]+)*:\s*', '', text)
            if not text or len(text) < 15:
                continue
            v += 1
            rows.append(p(
                text, "Bhagavad Gita", "Hinduism", None, "primary",
                f"Chapter {ch_num}", f"BG {ch_num}.{v}",
            ))
    return save(rows, "bhagavad_gita")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Dhammapada  (SuttaCentral HTML – Bhikkhu Sujato)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_dhammapada():
    with open(
        DATASETS / "Sayings-of-the-Dhamma-sujato-2025-08-25.html", encoding='utf-8'
    ) as f:
        soup = BeautifulSoup(f, 'lxml')

    # Build section-id → chapter-name map
    ch_map = {}
    for sec in soup.find_all('section', id=re.compile(r'^dhp\d')):
        h = sec.find(['h1', 'h2', 'h3'])
        if h:
            ch_map[sec.get('id')] = h.get_text(strip=True)

    rows = []
    for art in soup.find_all('article', id=re.compile(r'^dhp\d+$')):
        vid  = art.get('id')
        vnum = int(re.search(r'\d+', vid).group())
        par  = art.find_parent('section', id=re.compile(r'^dhp\d'))
        ch   = ch_map.get(par.get('id') if par else '', f"Dhp {vnum}")
        tag  = art.find('p')
        if not tag:
            continue
        text = clean(tag.get_text(separator=' ', strip=True))
        text = re.sub(r'\s*\d+\s*$', '', text).strip()   # trailing footnote digits
        if not text:
            continue
        rows.append(p(
            text, "Dhammapada", "Buddhism", "Theravada", "primary",
            ch, f"Dhp {vnum}",
        ))
    return save(rows, "dhammapada")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. Udana  (SuttaCentral HTML – Bhikkhu Sujato)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_udana():
    with open(
        DATASETS / "Heartfelt-Sayings-sujato-2025-08-25.html", encoding='utf-8'
    ) as f:
        soup = BeautifulSoup(f, 'lxml')

    rows = []
    for art in soup.find_all('article', id=re.compile(r'^ud\d+\.\d+')):
        aid = art.get('id')
        m   = re.match(r'ud(\d+)\.(\d+)', aid)
        if not m:
            continue
        ch, su     = m.group(1), m.group(2)
        prev_h1    = art.find_previous('h1')
        ch_name    = prev_h1.get_text(strip=True) if prev_h1 else f"Chapter {ch}"
        paras      = [clean(tag.get_text(separator=' ')) for tag in art.find_all('p')
                      if tag.get_text(strip=True)]
        text = ' '.join(paras)
        if not text or len(text) < 20:
            continue
        rows.append(p(
            text, "Udana", "Buddhism", "Theravada", "secondary",
            ch_name, f"Ud {ch}.{su}",
        ))
    return save(rows, "udana")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. Yoga Sutras  (PDF – James H. Woods 1914)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_yoga_sutras():
    path = DATASETS / "2015.40668.Yoga-system-Of-Patanjali_text.pdf"
    with pdfplumber.open(path) as pdf:
        full_text = '\n'.join(page.extract_text() or '' for page in pdf.pages)

    pada_names = {1:"Samadhi-Pada", 2:"Sadhana-Pada", 3:"Vibhuti-Pada", 4:"Kaivalya-Pada"}
    book_map   = {'i': 1, 'ii': 2, 'iii': 3, 'iv': 4}

    # Sutras appear inline as "i. N text" in the compact Translation section.
    sutra_re = re.compile(r'\b(i{1,3}v?|iv)\.\s+(\d{1,2})\s+', re.IGNORECASE)

    # Restrict to the "Translation without Comment" section to avoid duplicates
    trans_start = re.search(r'TRANSLATION OF THE YOGA', full_text, re.IGNORECASE)
    trans_end   = re.search(r'\nBOOK\s+(?:THE\s+)?FIRST\s*[—\-]\s*CONCENTRATION', full_text, re.IGNORECASE)
    search_text = (
        full_text[trans_start.start():trans_end.start()]
        if trans_start and trans_end and trans_end.start() > trans_start.start()
        else full_text
    )

    # Collect first occurrence of each (book, sutra_num) key
    markers = list(sutra_re.finditer(search_text))
    seen: dict = {}
    for i, m in enumerate(markers):
        book_num = book_map.get(m.group(1).lower(), 0)
        if not book_num:
            continue
        sutra_num = int(m.group(2))
        key = (book_num, sutra_num)
        if key in seen:
            continue
        end  = markers[i + 1].start() if i + 1 < len(markers) else len(search_text)
        text = clean(search_text[m.end():end])
        if not text or len(text) < 10 or is_arabic(text):
            continue
        seen[key] = (text[:400], pada_names.get(book_num, f"Pada {book_num}"), f"YS {book_num}.{sutra_num}")

    rows = [p(t, "Yoga Sutras", "Hinduism", None, "secondary", pada, ref)
            for (_, __), (t, pada, ref) in sorted(seen.items())]

    if not rows:
        for i, seg in enumerate(re.split(r'\n\s*\n', full_text), 1):
            seg = clean(seg)
            if len(seg) > 20 and not is_arabic(seg):
                rows.append(p(seg, "Yoga Sutras", "Hinduism", None, "secondary",
                              "Yoga Sutras", f"YS para.{i}"))
    return save(rows, "yoga_sutras")

# ═══════════════════════════════════════════════════════════════════════════════
# 10. Sahih al-Bukhari  (PDF – Muhsin Khan)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_sahih_bukhari():
    path = DATASETS / "en_Sahih_Al-Bukhari.pdf"
    print("    (extracting PDF — may take a minute…)", end='\r', flush=True)
    with pdfplumber.open(path) as pdf:
        full_text = '\n'.join(page.extract_text() or '' for page in pdf.pages)

    narrated_re = re.compile(r'Narrated\s+[^:]{3,80}:', re.IGNORECASE)
    markers     = list(narrated_re.finditer(full_text))

    rows = []
    for i, m in enumerate(markers):
        end  = markers[i + 1].start() if i + 1 < len(markers) else len(full_text)
        text = clean(full_text[m.end():end])
        if not text or len(text) < 15 or is_arabic(text):
            continue
        rows.append(p(
            text[:2000], "Sahih al-Bukhari", "Islam", "Sunni", "secondary",
            "Sahih al-Bukhari", f"Bukhari {i + 1}",
        ))
    return save(rows, "sahih_bukhari")

# ═══════════════════════════════════════════════════════════════════════════════
# 11. Kitab al-Kafi  (zip of djvu.txt – Muhammad Sarwar)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_kitab_al_kafi():
    zip_path  = DATASETS / "alkafi_201601.zip"
    # Handles both "Ch. N" (vols 3-8) and "CH Na" (part 2 / Usul volumes)
    marker_re = re.compile(r'H\s+(\d+),\s+Ch[.\s]+([A-Za-z0-9]+),\s+h\s+(\d+)', re.IGNORECASE)
    matn_re   = re.compile(
        r'(?:has said the following|who has said|said the following|the following)\s*:\s*"?',
        re.IGNORECASE,
    )

    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for fname in sorted(z.namelist()):
            if not fname.endswith('.txt'):
                continue
            with z.open(fname) as f:
                content = f.read().decode('utf-8', errors='replace')
            markers = list(marker_re.finditer(content))
            for i, m in enumerate(markers):
                raw = content[m.end() : markers[i + 1].start() if i + 1 < len(markers) else len(content)]
                mm  = matn_re.search(raw)
                text = clean((raw[mm.end():] if mm else raw)
                              .replace('DivineSupremeCovenantBody', ''))
                text = text.strip('"').strip()
                if not text or len(text) < 15 or is_arabic(text):
                    continue
                rows.append(p(
                    text[:2000], "Kitab al-Kafi", "Islam", "Shia", "secondary",
                    f"Chapter {m.group(2)}", f"Kafi H.{m.group(1)}",
                ))
    return save(rows, "kitab_al_kafi")

# ═══════════════════════════════════════════════════════════════════════════════
# 12. Apostolic Constitutions  (PDF – William Whiston)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_apostolic_constitutions():
    path = DATASETS / "apostolic-constitutions-william-whiston.pdf"
    with pdfplumber.open(path) as pdf:
        full_text = '\n'.join(page.extract_text() or '' for page in pdf.pages)

    book_re = re.compile(r'\bBOOK\s+([IVX]+)\b', re.IGNORECASE)
    # Chapters use Roman numerals: "Chapter I -", "Chapter II -", etc.
    ch_re   = re.compile(r'Chapter\s+([IVX]+)\s*[-–]', re.IGNORECASE)

    # Split on chapter markers; parts interleave [preamble, roman_num, content, ...]
    parts = ch_re.split(full_text)
    current_book = "I"
    rows = []

    for i in range(0, len(parts) - 2, 2):
        chunk = parts[i]
        bm = list(book_re.finditer(chunk))
        if bm:
            current_book = bm[-1].group(1).upper()
        ch_num = parts[i + 1]
        text   = clean(parts[i + 2])
        if not text or len(text) < 30:
            continue
        rows.append(p(
            text[:3000], "Apostolic Constitutions", "Christianity", "Catholic", "secondary",
            f"Book {current_book}", f"Apost.Const. {current_book}.{ch_num}",
        ))

    if len(rows) < 20:   # paragraph fallback
        rows = []
        for i, seg in enumerate(re.split(r'\n\s*\n', full_text), 1):
            seg = clean(seg)
            if len(seg) > 80:
                rows.append(p(
                    seg[:3000], "Apostolic Constitutions", "Christianity", "Catholic", "secondary",
                    "Apostolic Constitutions", f"Apost.Const. para.{i}",
                ))
    return save(rows, "apostolic_constitutions")

# ═══════════════════════════════════════════════════════════════════════════════
# 13. Visuddhimagga  (PDF – Bhikkhu Nanamoli) — chapter-level segmentation
# ═══════════════════════════════════════════════════════════════════════════════
def parse_visuddhimagga():
    path = DATASETS / "Visuddhimagga.pdf"
    print("    (extracting PDF — may take a minute…)", end='\r', flush=True)
    with pdfplumber.open(path) as pdf:
        full_text = '\n'.join(page.extract_text() or '' for page in pdf.pages)

    # Paragraphs in each chapter are numbered: "1. [1] text...", "2. Here is..."
    # Join pages with double-newline so page boundaries act as paragraph breaks,
    # then split on the numbered-paragraph pattern.
    with pdfplumber.open(path) as pdf2:
        pages = [pg.extract_text() or '' for pg in pdf2.pages]
    body_text = '\n\n'.join(pages[60:])   # skip front-matter (~60 pages)
    para_re   = re.compile(r'(?m)^\d+\.\s+')
    parts     = para_re.split(body_text)
    rows = []
    for i, seg in enumerate(parts, 1):
        seg = clean(seg)
        if len(seg) < 100 or is_arabic(seg):
            continue
        rows.append(p(
            seg[:3000], "Visuddhimagga", "Buddhism", "Theravada", "secondary",
            "Visuddhimagga", f"Vism. para.{i}",
        ))
    return save(rows, "visuddhimagga")

# ═══════════════════════════════════════════════════════════════════════════════
# 14. Sayings of the Desert Fathers  (djvu.txt – Benedicta Ward)
# ═══════════════════════════════════════════════════════════════════════════════
def parse_desert_fathers():
    with open(
        DATASETS / "sayings-of-the-desert-fathers_djvu.txt",
        encoding='utf-8', errors='replace',
    ) as f:
        content = f.read()

    # Clean OCR artifacts: [N] page markers and short page-header lines
    content = re.sub(r'\[\d+\]', '', content)
    content = re.sub(r'\[\d+\s*\n', '\n', content)
    content = re.sub(r'^.{1,60}\[\d+\s*$', '', content, flags=re.MULTILINE)

    # Locate first numbered saying
    ms = re.search(r'\n\s*1\.\s+', content)
    if ms:
        content = content[ms.start():]

    saying_re  = re.compile(r'\n\s*(\d+)\.\s+')
    father_re  = re.compile(r'(?:Abba|Amma)\s+([A-Z][a-z]+(?:\s+[a-z]+)*)', re.IGNORECASE)
    parts      = saying_re.split(content)

    current_father = "Unknown"
    rows = []
    i = 1
    while i + 1 < len(parts):
        saying_num = parts[i]
        raw        = parts[i + 1]
        i += 2

        fm = father_re.search(raw[:200])
        if fm:
            current_father = fm.group(1).strip().title()

        text = clean(raw)
        text = re.sub(r'\s*\d+\.\s*$', '', text).strip()
        if not text or len(text) < 15:
            continue
        rows.append(p(
            text, "Desert Fathers", "Christianity", "Orthodox", "secondary",
            current_father, f"DF {current_father} {saying_num}",
        ))
    return save(rows, "desert_fathers")

# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print("Stage 0 - Parsing all 14 sources\n")
    print(f"  {'Passages':>8}  Source")
    print(f"  {'-' * 8}  {'-' * 30}")

    parse_quran()
    parse_net_bible()
    parse_brenton()
    parse_tanakh()
    parse_mishnah()
    parse_bhagavad_gita()
    parse_dhammapada()
    parse_udana()
    parse_yoga_sutras()
    parse_sahih_bukhari()
    parse_kitab_al_kafi()
    parse_apostolic_constitutions()
    parse_visuddhimagga()
    parse_desert_fathers()

    total = sum(
        sum(1 for _ in open(OUTPUT / f, encoding='utf-8'))
        for f in OUTPUT.glob("*.jsonl")
    )
    print(f"\n  {'-' * 8}  {'-' * 30}")
    print(f"  {total:>8}  TOTAL passages")
    print(f"\n  Output → {OUTPUT}")
