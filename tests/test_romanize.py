from app.pipeline.align import make_line
from app.pipeline.romanize import detect_language_from_text, detect_script, romanize_line, zh_normalize


def rom(text, lang=None):
    ln = make_line(1, 0, 3, text)
    romanize_line(ln, lang)
    return ln


def test_zh_traditional_pinyin():
    ln = rom("你是我的眼", "zh")
    assert ln["roman"] == "nǐ shì wǒ de yǎn"
    assert [w["r"] for w in ln["words"]] == ["nǐ", "shì", "wǒ", "de", "yǎn"]


def test_zh_polyphone_context():
    # 長大 → zhǎng dà (context), not cháng
    assert rom("長大", "zh")["roman"] == "zhǎng dà"


def test_zh_with_latin_passthrough():
    ln = rom("我愛你 baby", "zh")
    assert ln["roman"] == "wǒ ài nǐ baby"
    assert ln["words"][-1]["r"] == ""


def test_japanese_hepburn():
    r = rom("夜に駆ける", "ja")["roman"].replace(" ", "")
    assert r.startswith("yoruni") and "kake" in r


def test_japanese_kanji_only_line_uses_song_language():
    assert detect_script("世界", "ja") == "ja"
    assert detect_script("世界", "zh") == "zh"


def test_korean():
    assert rom("사랑해", "ko")["roman"] == "saranghae"


def test_cyrillic_unidecode():
    assert rom("Привет мир")["roman"] == "Privet mir"


def test_english_has_no_roman():
    ln = rom("Never gonna give you up", "en")
    assert ln["roman"] == "" and all(w["r"] == "" for w in ln["words"])


def test_zh_taiwan_characters_words_kept():
    # default: Taiwan standard characters, the words stay as sung (no 软件→軟體 swap)
    assert zh_normalize("我们在这里面等着") == "我們在這裡面等著"
    assert zh_normalize("软件很好用") == "軟件很好用"
    assert zh_normalize("软件很好用", "s2twp") == "軟體很好用"            # opt-in vocabulary swap
    # already traditional but with non-Taiwan variants: normalised, nothing else touched
    assert zh_normalize("裏面爲什麼着急") == "裡面為什麼著急"
    assert zh_normalize("今晚的燈光很溫柔") == "今晚的燈光很溫柔"
    assert zh_normalize("公里外的皇后") == "公里外的皇后"                 # ambiguous characters left alone
    assert zh_normalize("后来我们一起干杯") == "後來我們一起乾杯"         # known OpenCC slip fixed
    assert zh_normalize("hello") == "hello"
    assert zh_normalize("软件", "none") == "软件"


def test_simplified_detection_and_whole_song_decision():
    from app.pipeline.romanize import simplified_score
    from app.pipeline.align import make_line
    from app.pipeline.store import finalize_doc, new_doc
    assert simplified_score("我们在这里") >= 2 and simplified_score("我們在這裡") == 0
    assert simplified_score("公里只有一里") == 0
    # one line is all ambiguous characters ("后面") — the song is simplified, so it still converts
    doc = new_doc("x" * 11, "zh", "lrclib", [make_line(1, 1, 2, "我们说过的话"), make_line(2, 2, 3, "后面")])
    out = finalize_doc(doc)
    assert [l["text"] for l in out["lines"]] == ["我們說過的話", "後面"]
    assert all(len(l["words"]) == len(l["text"]) for l in out["lines"])    # word timings kept


def test_detect_language():
    assert detect_language_from_text("夜に駆ける 沈むように") == "ja"
    assert detect_language_from_text("사랑해요 너를") == "ko"
    assert detect_language_from_text("你是我的眼") == "zh"
    assert detect_language_from_text("hello world") == "en"
    assert detect_language_from_text("") == "en"
