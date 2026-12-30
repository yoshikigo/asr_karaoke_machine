"""Script detection, romanisation (pinyin / Hepburn / Revised Romanization / unidecode) and zh normalisation."""
from __future__ import annotations

import re
from functools import lru_cache

HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
KANA = re.compile(r"[぀-ヿㇰ-ㇿｦ-ﾟ]")
HANGUL = re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
OTHER = re.compile(r"[Ѐ-ӿ֐-׿؀-ۿ฀-๿ऀ-ॿͰ-Ͽ]")


def detect_script(text: str, song_lang: str | None = None) -> str:
    """zh | ja | ko | latin | other | none"""
    if KANA.search(text):
        return "ja"
    if HANGUL.search(text):
        return "ko"
    if HAN.search(text):
        return "ja" if song_lang == "ja" else "zh"
    if OTHER.search(text):
        return "other"
    if LATIN.search(text):
        return "latin"
    return "none"


def detect_language_from_text(text: str) -> str:
    counts = {"ja": len(KANA.findall(text)), "ko": len(HANGUL.findall(text)), "zh": len(HAN.findall(text)),
              "en": len(LATIN.findall(text))}
    if counts["ja"] >= 3:
        return "ja"
    best = max(counts, key=counts.get)
    return best if counts[best] else "en"


# ---------------------------------------------------------------- converters
@lru_cache(maxsize=4)
def _opencc(config: str):
    import opencc
    return opencc.OpenCC(config)


# Characters that look simplified but are also ordinary traditional characters (公里, 皇后, 只有, 干戈 …):
# they don't prove a text is simplified.
_AMBIG = set("里干后台发范征准冲历钟斗云余叶复苏松系只面制卷舍沈谷丑才千万乃了")
# Known OpenCC slips, fixed after converting (each keeps the length so word timings survive).
_TW_FIX = [("一起幹杯", "一起乾杯"), ("幹杯", "乾杯")]


def simplified_score(text: str) -> int:
    """Number of characters that only exist in simplified Chinese."""
    try:
        s2t, t2s = _opencc("s2t"), _opencc("t2s")
    except Exception:
        return 0
    return sum(1 for ch in set(text) if HAN.match(ch) and ch not in _AMBIG
               and s2t.convert(ch) != ch and t2s.convert(ch) == ch) if text else 0


def traditional_score(text: str) -> int:
    """Number of characters that only exist in traditional Chinese."""
    try:
        t2s = _opencc("t2s")
    except Exception:
        return 0
    return sum(1 for ch in set(text) if HAN.match(ch) and t2s.convert(ch) != ch) if text else 0


def zh_normalize(text: str, config: str = "tw", simplified: bool | None = None) -> str:
    """Taiwan standard traditional characters.
    tw (default): simplified text → s2tw, traditional text → t2tw (裏→裡, 爲→為, 着→著); words are kept as sung.
    s2twp: also swaps vocabulary to Taiwan usage (软件→軟體) — changes what the subtitles say vs the singer.
    `simplified` lets the caller decide for a whole song so short lines aren't guessed one by one."""
    if not config or config == "none" or not HAN.search(text):
        return text
    try:
        if config == "tw":
            simp = simplified or simplified_score(text) > 0     # a song in simplified, or this line has simplified
            out = _opencc("s2tw" if simp else "t2tw").convert(text)
        else:
            out = _opencc(config).convert(text)
    except Exception:
        return text
    for a, b in _TW_FIX:
        out = out.replace(a, b)
    return out


@lru_cache(maxsize=1)
def _kakasi():
    import pykakasi
    return pykakasi.kakasi()


def _spans_zh(text: str) -> list[tuple[int, int, str]]:
    from pypinyin import Style, pinyin

    spans = []
    for i, ch in enumerate(text):
        if HAN.match(ch):
            r = pinyin(ch, style=Style.TONE, heteronym=False, errors="ignore")
            spans.append((i, i + 1, r[0][0] if r and r[0] else ""))
    # context-aware readings for polyphones: re-run on the whole line and align by Han index
    han_idx = [s for s in spans]
    if han_idx:
        from pypinyin import Style as St, lazy_pinyin
        han = "".join(text[a] for a, _, _ in han_idx)
        # pypinyin's phrase dictionary is mostly Simplified: read polyphones (著/長/了…) from a t2s copy
        try:
            simp = _opencc("t2s").convert(han)
            if len(simp) == len(han):
                han = simp
        except Exception:
            pass
        full = lazy_pinyin(han, style=St.TONE, errors="ignore")
        if len(full) == len(han_idx):
            spans = [(a, b, full[k]) for k, (a, b, _) in enumerate(han_idx)]
    return spans


def _spans_ja(text: str) -> list[tuple[int, int, str]]:
    spans = []
    pos = 0
    for item in _kakasi().convert(text):
        orig = item.get("orig", "")
        if not orig:
            continue
        idx = text.find(orig, pos)
        if idx < 0:
            continue
        rom = (item.get("hepburn") or "").strip()
        if rom and rom != orig:
            spans.append((idx, idx + len(orig), rom))
        pos = idx + len(orig)
    return spans


def _spans_ko(text: str) -> list[tuple[int, int, str]]:
    from korean_romanizer.romanizer import Romanizer

    spans = []
    for m in re.finditer(r"[가-힯ᄀ-ᇿ㄰-㆏]+", text):
        try:
            spans.append((m.start(), m.end(), Romanizer(m.group(0)).romanize()))
        except Exception:
            pass
    return spans


def _spans_other(text: str) -> list[tuple[int, int, str]]:
    from unidecode import unidecode

    spans = []
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        if OTHER.search(w):
            spans.append((m.start(), m.end(), unidecode(w)))
    return spans


def roman_spans(text: str, lang: str) -> list[tuple[int, int, str]]:
    if lang == "zh":
        return _spans_zh(text)
    if lang == "ja":
        return _spans_ja(text)
    if lang == "ko":
        return _spans_ko(text)
    if lang == "other":
        return _spans_other(text)
    return []


def _word_offsets(text: str, words: list[dict]) -> list[tuple[int, int]]:
    offs, pos = [], 0
    for w in words:
        t = w["t"]
        i = text.find(t, pos)
        if i < 0:
            i = pos
        offs.append((i, i + len(t)))
        pos = i + len(t)
    return offs


def romanize_line(line: dict, song_lang: str | None = None) -> dict:
    """Fill line['roman'] and each word['r'] in place. Returns the line."""
    text = line.get("text", "")
    lang = detect_script(text, song_lang)
    words = line.get("words") or []
    for w in words:
        w["r"] = ""
    if lang in ("latin", "none"):
        line["roman"] = ""
        return line
    spans = roman_spans(text, lang)
    if not spans:
        line["roman"] = ""
        return line
    offs = _word_offsets(text, words)
    used = set()
    for w, (a, b) in zip(words, offs):
        parts = []
        for k, (sa, sb, r) in enumerate(spans):
            if k in used or not r:
                continue
            if sa < b and sb > a:  # overlap
                # assign a span to the word where it starts (avoid duplicate across words)
                if sa >= a or not parts:
                    parts.append(r)
                    used.add(k)
        w["r"] = " ".join(parts)
    # line roman: words' roman, latin words kept as-is so the reading stays intact
    seq = []
    for w in words:
        if w["r"]:
            seq.append(w["r"])
        elif LATIN.search(w["t"]):
            seq.append(w["t"])
    line["roman"] = " ".join(seq)
    return line


def romanize_doc(doc: dict, ids: list[int] | None = None) -> dict:
    lang = doc.get("language")
    for ln in doc.get("lines", []):
        if ids is None or ln.get("id") in ids:
            romanize_line(ln, lang)
    return doc


def needs_romanization(doc: dict) -> bool:
    return any(detect_script(ln.get("text", ""), doc.get("language")) not in ("latin", "none")
               for ln in doc.get("lines", []))
