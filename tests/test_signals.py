import pytest

from curate.signals import cps_bounds, compute_signals, has_repetition, with_whisper
from factories import clip, stats, tr, words

LOOP = "ठीक है जी " * 4
EN = "my name is ram"


def flags(cfg, c=None, b="same", st=None, bounds=None):
    c = c or clip()
    b = tr(c.text_a, c.language_sarvam) if b == "same" else b
    s = compute_signals(c, b, st or stats(), bounds or {}, cfg)
    return set(s.hard_flags) | set(s.soft_flags), s


def test_clean_clip_has_no_flags(cfg):
    f, s = flags(cfg)
    assert f == set() and s.cer_agreement == 0 and s.lid_agree is True and s.whisper_conf is None


@pytest.mark.parametrize("flag,kind,kw", [
    ("both_empty", "hard", dict(c=clip(""), b=tr("", None))),
    ("both_empty", "hard", dict(c=clip(""), b=None)),
    ("repetition", "hard", dict(c=clip(LOOP), b=tr("कुछ और ही बात"))),
    ("repetition_agreed", "soft", dict(c=clip(LOOP))),
    ("b_repetition", "soft", dict(b=tr(LOOP))),
    ("text_on_silence", "hard", dict(st=stats(speech=0.02))),
    ("script_mismatch", "hard", dict(c=clip(EN), b=tr(EN))),
    ("script_a_mismatch", "soft", dict(c=clip(EN), b=tr())),
    ("heavy_overlap", "hard", dict(c=clip(overlap_ratio=0.5, overlap_flag=True))),
    ("overlap", "soft", dict(c=clip(overlap_ratio=0.1, overlap_flag=True))),
    ("low_snr", "hard", dict(st=stats(snr=3))),
    ("noisy", "soft", dict(st=stats(snr=8))),
    ("clipping", "soft", dict(st=stats(clipping=0.05))),
    ("lid_disagree", "soft", dict(b=tr(lang="mr-IN"))),
    ("b_truncated", "soft", dict(b=tr(truncated=True))),
    ("low_coverage", "soft", dict(c=clip(words=words((0, 0.5))))),
    ("chars_per_sec", "soft", dict(bounds={"hi": (10, 20)})),
])
def test_each_flag(cfg, flag, kind, kw):
    _, s = flags(cfg, **kw)
    assert flag in (s.hard_flags if kind == "hard" else s.soft_flags)


def test_english_clip_in_a_hindi_file_keeps_its_script(cfg):
    f, s = flags(cfg, c=clip(EN, "hi-IN"), b=tr(EN, "en-IN"))
    assert s.script_ok and f == {"lid_disagree"}


def test_missing_or_empty_b(cfg):
    for b in (None, tr("", None)):
        _, s = flags(cfg, b=b)
        assert s.cer_agreement is None and s.lid_agree is None and not s.hard_flags


def test_good_coverage_not_flagged(cfg):
    _, s = flags(cfg, c=clip(words=words((0, 1.2), (1.3, 2.6))))
    assert s.coverage > 0.9 and not s.soft_flags


def test_repetition_needs_three(cfg):
    assert not has_repetition("ठीक है जी " * 2, cfg.signals)
    assert has_repetition("ठीक है जी " * 3, cfg.signals)


def test_cps_bounds(cfg):
    same = [clip() for _ in range(20)]
    lo, hi = cps_bounds(same, cfg)["hi"]
    rate = len(same[0].text_a) / 3
    assert lo < rate < hi
    assert hi < rate * 2
    few = cps_bounds(same + [clip(lang="ta-IN")], cfg)
    assert few["ta"] == few["*"]
    assert cps_bounds([], cfg) == {}


def test_with_whisper(cfg):
    _, s = flags(cfg)
    out = with_whisper(s, clip(), tr(source="whisper", avg_logprob=-0.1, no_speech_prob=0.95), cfg)
    assert out.whisper_conf == pytest.approx(0.905, abs=0.01)
    assert "no_speech" in out.hard_flags and "no_speech" not in s.hard_flags
    empty = with_whisper(s, clip(""), tr("", source="whisper", no_speech_prob=0.95), cfg)
    assert "no_speech" not in empty.hard_flags


def test_heavily_code_mixed_hindi_is_not_a_script_mismatch(cfg):
    text = "मेरा account number please check कर दीजिए"
    f, s = flags(cfg, c=clip(text), b=tr(text))
    assert s.script_ok and f == set()
