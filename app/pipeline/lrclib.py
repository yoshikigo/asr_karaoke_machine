"""LRCLIB (lrclib.net) synced-lyrics lookup."""
from __future__ import annotations

import re

import httpx

from ..config import VERSION

NOISE = [
    r"official\s*(music\s*)?(video|mv|audio|lyric(s)?\s*video)", r"\bmv\b", r"\bm/v\b", r"lyric(s)?\s*video",
    r"\blyrics?\b", r"\bhd\b", r"\b4k\b", r"\bhq\b", r"官方\s*(完整版)?\s*(mv|MV|音樂錄影帶|版)?", r"完整版", r"歌詞版",
    r"動態歌詞", r"高音質", r"中字", r"字幕", r"[\(\[【（]\s*live\b", r"\bvisualizer\b", r"\baudio\b",
]
_NOISE = [re.compile(p, re.I) for p in NOISE]
_BRACKETS = re.compile(r"[\(\[【（][^\)\]】）]*[\)\]】）]")


def clean_title(title: str) -> str:
    t = title or ""
    # keep content of 「」『』 (often the song name) but strip other bracketed noise
    t = _BRACKETS.sub(lambda m: " " if any(p.search(m.group(0)) for p in _NOISE) else m.group(0), t)
    for p in _NOISE:
        t = p.sub(" ", t)
    t = re.sub(r"\s*[|｜]\s*.*$", "", t)  # "Song | Channel name" tails
    return re.sub(r"\s{2,}", " ", t).strip(" -–—_·")


def guess_track_artist(info: dict) -> tuple[str | None, str | None]:
    track, artist = info.get("track"), info.get("artist")
    if track:
        return track, (artist.split(",")[0].strip() if artist else None)
    title = clean_title(info.get("title") or "")
    m = re.match(r"^(.+?)\s*[「『【\[](.+?)[」』】\]]", title)
    if m:
        return m.group(2).strip(), m.group(1).strip()
    m = re.match(r"^(.+?)\s+[-–—]\s+(.+)$", title)
    if m:
        return clean_title(m.group(2)), m.group(1).strip()
    uploader = (info.get("uploader") or info.get("channel") or "")
    uploader = re.sub(r"\s*-\s*Topic$|VEVO$|Official$|官方頻道$", "", uploader, flags=re.I).strip() or None
    return title or None, uploader


_CJKRUN = re.compile(r"[぀-ヿ㐀-鿿가-힯][぀-ヿ㐀-鿿가-힯\s·・]*")


def _cjk_part(s: str | None) -> str | None:
    if not s:
        return None
    m = _CJKRUN.search(s)
    return m.group(0).strip() if m else None


def _simplified(c: dict) -> bool:
    from .romanize import simplified_score
    return simplified_score(c.get("syncedLyrics") or "") >= 3


def pick_candidate(cands: list[dict], duration: float | None, tol: float) -> dict | None:
    """Synced entries whose length fits; traditional-script ones first, then the closest length."""
    synced = [c for c in cands if c.get("syncedLyrics") and not c.get("instrumental")]
    if duration:
        synced = [c for c in synced if c.get("duration") and abs(float(c["duration"]) - duration) <= tol]
    synced.sort(key=lambda c: (_simplified(c), abs(float(c.get("duration") or 0) - (duration or 0)) if duration else 0))
    return synced[0] if synced else None


def _zh_variants(s: str | None) -> list[str]:
    """周杰倫 / 周杰伦: LRCLIB entries are stored in either script."""
    if not s:
        return []
    out = [s]
    try:
        import opencc
        for cfg in ("t2s", "s2t"):
            v = opencc.OpenCC(cfg).convert(s)
            if v not in out:
                out.append(v)
    except Exception:  # noqa: BLE001 — opencc missing: keep the original only
        pass
    return out


_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9 .'&-]*[A-Za-z0-9]")


def _latin_part(s: str | None) -> str | None:
    m = _LATIN.search(s or "")
    return m.group(0).strip() if m else None


def search(base: str, track: str | None, artist: str | None, raw_title: str | None,
           duration: float | None, tol: float, client: httpx.Client | None = None,
           wide_tol: float = 45.0) -> dict | None:
    """Try several queries; take a synced entry within `tol` seconds of the video. If none is that close,
    accept the closest one within `wide_tol` (MVs often have a longer intro/outro): the import-time
    alignment then moves the lyrics onto the guide vocal."""
    own = client is None
    client = client or httpx.Client(timeout=20, headers={
        "User-Agent": f"karaoke-homelab/{VERSION} (+https://github.com/yoshikigo/asr_karaoke_machaine)"})
    try:
        queries = []
        if track:
            p = {"track_name": track}
            if artist:
                p["artist_name"] = artist
            queries.append(p)
        if track and artist:
            queries.append({"q": f"{artist} {track}"})
        # bilingual titles like "晴天 Sunny Day" / artists like "周杰倫 Jay Chou": try the CJK part alone,
        # in both traditional and simplified script, and the Latin artist name
        ct, ca = _cjk_part(track), _cjk_part(artist)
        for t in _zh_variants(ct or track):
            for a in [*_zh_variants(ca or artist), _latin_part(artist)]:
                if a:
                    queries.append({"track_name": t, "artist_name": a})
            queries.append({"q": f"{ca or artist or ''} {t}".strip()})
        if raw_title:
            queries.append({"q": clean_title(raw_title)})
        seen = set()
        near: dict | None = None
        for params in queries:
            key = tuple(sorted(params.items()))
            if key in seen or not any(params.values()):
                continue
            seen.add(key)
            try:
                r = client.get(f"{base}/api/search", params=params)
            except httpx.HTTPError:
                continue
            if r.status_code != 200:
                continue
            res = r.json() or []
            c = pick_candidate(res, duration, tol)
            if c:
                return c
            if duration and wide_tol > tol:
                w = pick_candidate(res, duration, wide_tol)
                if w and (near is None or abs(float(w["duration"]) - duration) < abs(float(near["duration"]) - duration)):
                    near = w
        return near
    finally:
        if own:
            client.close()
