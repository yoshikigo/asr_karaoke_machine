"""Stage D: words follow the syllable onsets of the guide vocal (synthetic envelopes, placeholder text)."""
import numpy as np

from app.pipeline import autoalign
from app.pipeline.align import make_line

HOP = autoalign.HOP_FINE


def voice(onsets, end, total=20.0, gaps=()):
    """Loudness (dB) and onset strength for syllables that start at `onsets` and run until the next one."""
    n = int(total / HOP)
    db = np.full(n, -55.0)
    o = np.zeros(n)
    marks = list(onsets) + [end]
    for a, b in zip(marks[:-1], marks[1:]):
        i, j = int(a / HOP), int(b / HOP)
        db[i:j] = -14.0 - np.linspace(0, 4, j - i)          # attack then slight decay
        db[max(i - 2, 0):i] = -22.0                           # small dip before each syllable
        o[i] = 1.0
        o[min(i + 1, n - 1)] = 0.5
    for a, b in gaps:                                         # breaths: real silence
        db[int(a / HOP):int(b / HOP)] = -55.0
    rng = np.random.default_rng(0)
    o += rng.uniform(0, 0.15, n)                              # flux noise
    return autoalign.env_from_db(db, HOP), np.clip(o, 0, 1)


def starts(ln):
    return [w["s"] for w in ln["words"]]


def test_words_move_to_syllables_with_held_note_and_breath():
    truth = [10.0, 10.25, 10.5, 11.8, 12.05, 12.3]           # quick run, breath, quick run, last one held
    env, o = voice(truth, end=15.0, gaps=[(10.8, 11.7)])
    ln = make_line(1, 10.0, 15.0, "一二三四五六")
    even = starts(ln)
    assert autoalign.fit_words_to_voice(ln, o, env.active(), HOP)
    got = starts(ln)
    err = np.abs(np.array(got) - truth)
    assert (err < 0.07).sum() >= 5, (got, truth)
    assert np.abs(np.array(even) - truth).mean() > 3 * err.mean()
    third = ln["words"][2]
    assert third["e"] < 11.0                                  # the wipe pauses during the breath
    assert ln["words"][-1]["e"] == 15.0 and ln["start"] == 10.0


def test_latin_words_weighted_by_length():
    truth = [5.0, 5.3, 6.6, 7.0]                              # "a" "little" "longer" "one"
    env, o = voice(truth, end=8.5)
    ln = make_line(1, 5.0, 8.5, "go little longer one")
    assert autoalign.fit_words_to_voice(ln, o, env.active(), HOP)
    assert np.abs(np.array(starts(ln)) - truth).max() < 0.1


def test_flat_voice_leaves_line_alone():
    n = int(20 / HOP)
    db = np.full(n, -55.0); db[int(3 / HOP):int(7 / HOP)] = -14.0
    env = autoalign.env_from_db(db, HOP)
    o = np.random.default_rng(1).uniform(0, 0.15, n)          # no clear syllables
    ln = make_line(1, 3.0, 7.0, "一二三四五")
    before = [dict(w) for w in ln["words"]]
    assert not autoalign.fit_words_to_voice(ln, o, env.active(), HOP)
    assert ln["words"] == before


def test_stage_in_run_alignment_and_skips_word_level_asr():
    truth = [2.0, 2.2, 2.4, 3.6, 3.8]
    env, o = voice(truth, end=5.0, total=10.0)
    doc = {"lines": [make_line(1, 2.0, 5.0, "一二三四五")], "offset_ms": 0, "language": "zh"}
    new, rep = autoalign.run_alignment(doc, None, env, None, "zh", stages=("snap", "words"), onset=o)
    assert rep["applied"] and rep["word_lines"] == 1 and "words" in rep["stages"]
    assert np.abs(np.array(starts(new["lines"][0])) - truth).max() < 0.08
    assert "逐字跟著人聲" in autoalign.summary_zh(rep)
    doc["lines"][0]["conf"] = 0.95
    assert autoalign.align_words(doc, env, o, skip_conf=0.9) == 0


def test_onsets_from_real_audio(tmp_path):
    """Tone bursts → spectral-flux onsets land on the bursts (decode + librosa path)."""
    import subprocess
    sr = 16000
    t = np.arange(int(sr * 4)) / sr
    y = np.zeros_like(t)
    marks = [0.5, 1.1, 1.5, 2.6]
    for k, a in enumerate(marks):
        m = (t >= a) & (t < a + 0.3)
        u = (t[m] - a) / 0.3
        env = np.minimum(1, u * 30) * (1 - u) ** 2                # quick attack, smooth release (no click)
        y[m] += 0.3 * np.sin(2 * np.pi * (220 + 60 * k) * t[m]) * env
    mp3 = tmp_path / "v.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", str(mp3)],
                   input=y.astype(np.float32).tobytes(), check=True)
    o = autoalign.vocal_onsets(mp3, tmp_path / "o.json")
    peaks = [i * HOP for i in range(1, len(o) - 1) if o[i] > 0.5 and o[i] >= o[i - 1] and o[i] >= o[i + 1]]
    for a in marks:
        assert min(abs(p - a) for p in peaks) < 0.06, (a, peaks)
    assert (tmp_path / "o.json").is_file()
    assert np.allclose(autoalign.vocal_onsets(mp3, tmp_path / "o.json"), o, atol=1 / 255)
