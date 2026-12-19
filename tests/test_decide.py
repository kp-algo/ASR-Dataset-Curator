import pytest

from curate.cache import ApiFailure, QuotaExhausted
from curate.decide import audit_sample, band, decide
from factories import clip, signals, tr, verdict

A = "मेरा नाम राम है"
OTHER = "कल बारिश होगी शायद"


def no_call(*_):
    raise AssertionError("must not be called")


def fails(exc):
    def f(*_):
        raise exc
    return f


def run(cfg, s, c=None, j=None, b=None, a=A):
    get_c = c if callable(c) else (lambda: c) if c else no_call
    get_j = j if callable(j) else (lambda cands, langs: j) if j else no_call
    return decide(clip(a), b or tr(), s, get_c, get_j, cfg)


@pytest.mark.parametrize("s,expected", [
    (signals(0.10), "accept"), (signals(0.11), "judge"), (signals(0.9), "judge"), (signals(None), "judge"),
    (signals(0.0, soft=["noisy"]), "judge"), (signals(0.0, hard=["low_snr"]), "reject"),
    (signals(0.0, lid=None), "accept"),
])
def test_band(cfg, s, expected):
    assert band(s, cfg) == expected


def test_agreement_accepted_without_calls(cfg):
    d = run(cfg, signals())
    assert (d.status, d.transcript, d.transcript_source, d.language) == ("accepted", A, "agreement", "hi-IN")


def test_hard_flags_reject_without_calls(cfg):
    d = run(cfg, signals(hard=["low_snr", "text_on_silence"]))
    assert d.status == "rejected" and d.reject_reasons == ["low_snr", "text_on_silence"]


def test_soft_flag_needs_c_to_agree(cfg):
    s = signals(0.05, soft=["noisy"])
    assert run(cfg, s, c=tr(source="whisper")).transcript_source == "vote"
    d = run(cfg, s, c=tr(OTHER, source="whisper"), j=verdict("unusable"))
    assert d.status == "rejected" and d.reject_reasons == ["judge_unusable"]


def test_b_and_c_outvote_a(cfg):
    d = run(cfg, signals(0.3), b=tr(OTHER), c=tr(OTHER, source="whisper"))
    assert (d.status, d.transcript, d.transcript_source) == ("accepted", OTHER, "vote")


def test_vote_settles_language_by_majority(cfg):
    s = signals(0.0, soft=["lid_disagree"], lid=False)
    d = run(cfg, s, b=tr(lang="mr-IN"), c=tr(lang="mr-IN", source="whisper"))
    assert (d.status, d.language) == ("accepted", "mr-IN")
    d = run(cfg, s, b=tr(lang="mr-IN"), c=tr(lang="ne-IN", source="whisper"), j=verdict("A", lang="mr-IN"))
    assert (d.transcript_source, d.language) == ("judge", "mr-IN")


def test_whisper_cannot_vote_for_itself(cfg):
    d = run(cfg, signals(0.3), b=tr(OTHER, source="whisper"), j=verdict("A"))
    assert (d.transcript_source, d.transcript) == ("judge", A)


def test_looping_whisper_cannot_vote(cfg):
    c = tr(source="whisper", compression_ratio=3.0)
    assert run(cfg, signals(0.3), b=tr(OTHER), c=c, j=verdict("A")).transcript_source == "judge"


def test_two_soft_flags_go_straight_to_judge(cfg):
    assert run(cfg, signals(soft=["noisy", "overlap"]), j=verdict("A")).transcript_source == "judge"


def test_low_agreement_and_low_confidence_flagged_for_human_check(cfg):
    c = tr("कुछ भी", source="whisper", avg_logprob=-1.5)
    d = run(cfg, signals(0.8), b=tr(OTHER), c=c)
    assert d.status == "needs_review" and d.reject_reasons == ["low_agreement_low_confidence"]


def test_whisper_hears_no_speech(cfg):
    d = run(cfg, signals(0.3), b=tr(OTHER), c=tr("", source="whisper", no_speech_prob=0.95))
    assert d.reject_reasons == ["no_speech"]


NEAR, FAR = A + " ज", A + " और तुम कौन हो भाई"


@pytest.mark.parametrize("v,status,source", [
    (verdict("B"), "accepted", "judge"),
    (verdict("A", conf=0.79), "needs_review", None),
    (verdict("corrected", NEAR), "accepted", "judge"),
    (verdict("corrected", FAR), "needs_review", None),
    (verdict("corrected", ""), "needs_review", None),
    (verdict("unusable"), "rejected", None),
    (verdict("A", issues=["multiple_speakers"]), "needs_review", None),
])
def test_verdict_rules(cfg, v, status, source):
    d = run(cfg, signals(soft=["noisy", "overlap"]), j=v, b=tr(OTHER))
    assert (d.status, d.transcript_source) == (status, source)
    assert d.judge_verdict == v.verdict and d.judge_confidence == v.confidence
    if status != "accepted":
        assert d.reject_reasons


def test_judge_choosing_an_empty_candidate_is_not_accepted(cfg):
    assert run(cfg, signals(None), a="", b=tr(OTHER), c=fails(ApiFailure("x")), j=verdict("A")).status == "needs_review"


@pytest.mark.parametrize("exc", [QuotaExhausted("q"), ApiFailure("x")])
def test_unavailable_services(cfg, exc):
    d = run(cfg, signals(0.3), b=tr(OTHER), c=fails(exc), j=verdict("B"))
    assert d.transcript == OTHER
    d = run(cfg, signals(0.3), b=tr(OTHER), c=fails(exc), j=fails(exc))
    assert d.status == "needs_review" and d.reject_reasons == ["judge_unavailable"]


def test_missing_b_is_never_accepted_on_a_alone(cfg):
    d = decide(clip(), None, signals(None, lid=None), fails(QuotaExhausted("q")), fails(QuotaExhausted("q")), cfg)
    assert d.status == "needs_review"
    d = decide(clip(), None, signals(None, lid=None), lambda: tr(source="whisper"), no_call, cfg)
    assert d.status == "accepted"


def test_audit_sample_is_stable(cfg):
    ids = [f"c{i}" for i in range(100)]
    assert len(audit_sample(ids, cfg)) == 5
    assert audit_sample(ids, cfg) == audit_sample(ids[::-1], cfg)
    assert len(audit_sample(["only"], cfg)) == 1 and audit_sample([], cfg) == []


def test_noisy_clip_is_flagged_for_human_check(cfg):
    d = run(cfg, signals(hard=["low_snr"]))
    assert d.status == "needs_review" and d.reject_reasons == ["low_snr"]
    assert d.transcript == ""


def test_noise_with_another_serious_fault_is_still_rejected(cfg):
    assert run(cfg, signals(hard=["low_snr", "text_on_silence"])).status == "rejected"


def test_heavy_overlap_is_flagged_when_transcripts_agree(cfg):
    d = run(cfg, signals(0.05, hard=["heavy_overlap"]))
    assert d.status == "needs_review" and d.reject_reasons == ["heavy_overlap"]


@pytest.mark.parametrize("s", [
    signals(0.5, hard=["heavy_overlap"]), signals(None, hard=["heavy_overlap"]),
    signals(0.05, hard=["heavy_overlap", "text_on_silence"]),
])
def test_heavy_overlap_is_rejected_otherwise(cfg, s):
    assert run(cfg, s).status == "rejected"


def test_judge_result_and_requirement_are_recorded(cfg):
    s, v = signals(soft=["noisy", "overlap"]), verdict("A", conf=0.5)
    judged = run(cfg, s, j=v)
    assert judged.judge_review_required and judged.judge_result == v
    waiting = run(cfg, s, j=fails(QuotaExhausted("daily")))
    assert waiting.judge_review_required and waiting.judge_result is None
    assert not run(cfg, signals()).judge_review_required


def test_overlap_stays_flagged_when_the_judge_cannot_hear_it(cfg):
    cfg = cfg.model_copy(update={"decide": cfg.decide.model_copy(update={"overlap_blind_judges": ["lenient"]})})
    lenient, strict = (verdict("A").model_copy(update={"model": m}) for m in ("lenient", "strict"))
    overlapped, clean = signals(soft=["noisy", "overlap"]), signals(soft=["noisy", "lid_disagree"])
    d = run(cfg, overlapped, j=lenient)
    assert (d.status, d.reject_reasons, d.judge_result) == ("needs_review", ["overlap_not_checked"], lenient)
    assert run(cfg, overlapped, j=strict).status == "accepted"
    assert run(cfg, clean, j=lenient).status == "accepted"
