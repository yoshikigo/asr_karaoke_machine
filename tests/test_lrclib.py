import httpx
import pytest

from app.pipeline import lrclib


@pytest.mark.parametrize("info,track,artist", [
    ({"title": "周杰倫 Jay Chou【晴天 Sunny Day】Official MV"}, "晴天 Sunny Day", "周杰倫 Jay Chou"),
    ({"title": "YOASOBI「夜に駆ける」Official Music Video"}, "夜に駆ける", "YOASOBI"),
    ({"title": "Oasis - Live Forever (Official HD Remastered Video)"}, "Live Forever", "Oasis"),
    ({"title": "五月天 - 突然好想你 (Live)"}, "突然好想你", "五月天"),
    ({"title": "x", "track": "Song", "artist": "A, B"}, "Song", "A"),
    ({"title": "孤勇者", "uploader": "陳奕迅 - Topic"}, "孤勇者", "陳奕迅"),
])
def test_guess(info, track, artist):
    assert lrclib.guess_track_artist(info) == (track, artist)


def test_pick_candidate_by_duration():
    c = [{"id": 1, "duration": 200, "syncedLyrics": "[00:01.00]a"},
         {"id": 2, "duration": 241, "syncedLyrics": "[00:01.00]b"},
         {"id": 3, "duration": 240, "syncedLyrics": None},
         {"id": 4, "duration": 239.5, "syncedLyrics": "[00:01.00]c", "instrumental": True}]
    assert lrclib.pick_candidate(c, 240, 4)["id"] == 2
    assert lrclib.pick_candidate(c, 100, 4) is None


def test_search_uses_cjk_fallback():
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        if req.url.params.get("track_name") == "晴天":
            return httpx.Response(200, json=[{"id": 9, "duration": 269, "syncedLyrics": "[00:29.00]測試歌詞"}])
        return httpx.Response(200, json=[])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    got = lrclib.search("https://lrclib.test", "晴天 Sunny Day", "周杰倫 Jay Chou", "x", 270, 4, client=client)
    assert got["id"] == 9
    assert any(p.get("track_name") == "晴天" and p.get("artist_name") == "周杰倫" for p in seen)


class _FakeClient:
    """Answers /api/search from a table keyed by the query; placeholder lyrics only."""
    def __init__(self, table):
        self.table, self.calls = table, []

    def get(self, url, params):
        import httpx
        self.calls.append(dict(params))
        key = tuple(sorted(params.items()))
        return httpx.Response(200, json=self.table.get(key, []), request=httpx.Request("GET", url))


def _entry(i, dur):
    return {"id": i, "trackName": "T", "artistName": "A", "duration": dur, "syncedLyrics": "[00:01.00]placeholder", "instrumental": False}


def test_search_tries_simplified_artist_and_latin_name():
    table = {(("artist_name", "周杰伦"), ("track_name", "晴天")): [_entry(7, 270)]}
    c = _FakeClient(table)
    got = lrclib.search("https://lrclib.test", "晴天 Sunny Day", "周杰倫 Jay Chou", "x", 271, 4, client=c)
    assert got["id"] == 7
    assert {"track_name": "晴天", "artist_name": "Jay Chou"} in c.calls or c.calls[-1] == {"track_name": "晴天", "artist_name": "周杰伦"}


def test_search_mv_length_falls_back_to_closest_within_wide_tolerance():
    table = {(("artist_name", "周杰倫"), ("track_name", "晴天")): [_entry(1, 182), _entry(2, 269), _entry(3, 280)]}
    got = lrclib.search("https://lrclib.test", "晴天 Sunny Day", "周杰倫 Jay Chou", "x", 318, 4, client=_FakeClient(table))
    assert got["id"] == 3                                   # 38 s off: closest, alignment fixes the offset
    assert lrclib.search("https://lrclib.test", "晴天", "周杰倫", "x", 400, 4, client=_FakeClient(table)) is None
    exact = {(("artist_name", "周杰倫"), ("track_name", "晴天")): [_entry(1, 280), _entry(9, 317)]}
    assert lrclib.search("https://lrclib.test", "晴天", "周杰倫", "x", 318, 4, client=_FakeClient(exact))["id"] == 9


def test_pick_candidate_prefers_traditional_script():
    simp = {"id": 1, "duration": 270, "syncedLyrics": "[00:01.00]我们这里说话\n[00:02.00]这样对吗", "instrumental": False}
    trad = {"id": 2, "duration": 272, "syncedLyrics": "[00:01.00]我們這裡說話\n[00:02.00]這樣對嗎", "instrumental": False}
    assert lrclib.pick_candidate([simp, trad], 270, 4)["id"] == 2            # traditional wins over a closer length
    assert lrclib.pick_candidate([simp], 270, 4)["id"] == 1                  # simplified still used (then converted)
