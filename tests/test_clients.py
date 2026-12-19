import json

import httpx
import pytest
import soundfile as sf

from conftest import SR, bursts
from curate.cache import Api, ApiFailure, AuthError
from curate.gnani import GnaniClient
from curate.judge import JudgeClient
from curate.sarvam import parse_result
from curate.whisper import WhisperClient


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "clip.wav"
    sf.write(p, bursts(2), SR, subtype="PCM_16")
    return p


def client(cls, tmp_path, cfg, replies, seen=None, key="k"):
    replies = list(replies)

    def handler(request):
        request.read()
        if seen is not None:
            seen.append(request)
        r = replies.pop(0)
        return r if isinstance(r, httpx.Response) else httpx.Response(200, json=r)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return cls(Api("svc", tmp_path / "cache", sleep=lambda s: None), cfg, key, http)


GNANI = {"success": True, "request_id": "r", "transcript": "नमस्ते", "model": "prisma-v3.0",
         "detected_language_code": "hi-IN", "processing_time": 0.6}


def test_gnani_request_and_parse(tmp_path, cfg, wav):
    seen = []
    t = client(GnaniClient, tmp_path, cfg, [GNANI], seen).transcribe(wav)
    assert (t.text, t.language, t.source) == ("नमस्ते", "hi-IN", "gnani")
    assert seen[0].headers["X-API-Key-ID"] == "k"
    for part in (b"indic-auto", b"verbatim", b"prisma-v3.0"):
        assert part in seen[0].content


def test_gnani_empty_transcript_is_valid(tmp_path, cfg, wav):
    t = client(GnaniClient, tmp_path, cfg, [{"success": True, "request_id": "r", "transcript": ""}]).transcribe(wav)
    assert t.text == "" and t.language is None


def test_gnani_truncated_flag_kept(tmp_path, cfg, wav):
    assert client(GnaniClient, tmp_path, cfg, [GNANI | {"truncated": True}]).transcribe(wav).truncated


def test_gnani_success_false_raises(tmp_path, cfg, wav):
    bad = {"success": False, "error": {"type": "X", "message": "no"}}
    with pytest.raises(ApiFailure):
        client(GnaniClient, tmp_path, cfg, [bad] * 5).transcribe(wav)


def test_missing_key_stops_run_but_cache_still_works(tmp_path, cfg, wav):
    client(GnaniClient, tmp_path, cfg, [GNANI]).transcribe(wav)
    keyless = client(GnaniClient, tmp_path, cfg, [], key="")
    assert keyless.transcribe(wav).text == "नमस्ते"
    other = wav.with_name("other.wav")
    sf.write(other, bursts(3), SR)
    with pytest.raises(AuthError):
        keyless.transcribe(other)


def test_whisper_parse(tmp_path, cfg, wav):
    raw = {"text": " hello ", "language": "Hindi", "segments": [
        {"start": 0, "end": 1, "avg_logprob": -0.2, "no_speech_prob": 0.1, "compression_ratio": 1.1},
        {"start": 1, "end": 4, "avg_logprob": -0.6, "no_speech_prob": 0.5, "compression_ratio": 2.6}]}
    seen = []
    t = client(WhisperClient, tmp_path, cfg, [raw], seen).transcribe(wav)
    assert (t.text, t.language) == ("hello", "hi-IN")
    assert t.avg_logprob == pytest.approx(-0.5)
    assert t.no_speech_prob == pytest.approx(0.4)
    assert t.compression_ratio == 2.6
    assert b'name="language"' not in seen[0].content


def test_whisper_without_segments(tmp_path, cfg, wav):
    t = client(WhisperClient, tmp_path, cfg, [{"text": "", "language": "english", "segments": []}]).transcribe(wav)
    assert t.avg_logprob is None and t.text == ""


def reply(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"status": "completed", "steps": [
        {"type": "thought"}, {"type": "model_output", "content": [{"type": "text", "text": text}]}]}


VERDICT = {"verdict": "B", "transcript": "x", "language": "hi-IN", "confidence": 0.9, "issues": []}


def test_judge_sends_audio_and_does_not_store(tmp_path, cfg, wav):
    seen = []
    r = client(JudgeClient, tmp_path, cfg, [reply(VERDICT)], seen).judge(wav, {"A": "a", "B": "b"}, ["hi-IN"])
    assert r.verdict == "B"
    body = json.loads(seen[0].content)
    assert body["store"] is False
    assert any(p["type"] == "audio" and len(p["data"]) > 1000 for p in body["input"])


@pytest.mark.parametrize("bad", ["not json", VERDICT | {"confidence": 7}, VERDICT | {"verdict": "D"},
                                 VERDICT | {"verdict": "C"}])
def test_judge_bad_output_retried_then_raises(tmp_path, cfg, wav, bad):
    c = client(JudgeClient, tmp_path, cfg, [reply(bad), reply(VERDICT)])
    assert c.judge(wav, {"A": "a", "B": "b"}, []).verdict == "B"
    with pytest.raises(ApiFailure):
        client(JudgeClient, tmp_path / "2", cfg, [reply(bad)] * 5).judge(wav, {"A": "a", "B": "b"}, [])


SARVAM = {
    "transcript": "नमस्ते जी. हाँ बोलिए",
    "language_code": "hi-IN", "language_probability": 0.95, "timestamps": None,
    "words": [{"text": "नमस्ते", "start": 0.1, "end": 0.6}, {"text": "जी.", "start": None, "end": None},
              {"text": "हाँ", "start": 2.1, "end": 2.4}, {"text": "बोलिए", "start": 2.5, "end": 3.0}],
    "diarized_transcript": {"entries": [
        {"transcript": "नमस्ते जी.", "start_time_seconds": 0.0, "end_time_seconds": 1.0, "speaker_id": "0"},
        {"transcript": "हाँ बोलिए", "start_time_seconds": 2.0, "end_time_seconds": 3.1, "speaker_id": "1"}]},
}


def test_sarvam_assigns_words_to_speakers():
    r = parse_result("f", SARVAM, 4.0, diarized=True, gap_s=0.5)
    assert (r.language, r.language_prob) == ("hi-IN", 0.95)
    assert [t.speaker for t in r.turns] == ["0", "1"]
    assert [w.text for w in r.turns[0].words] == ["नमस्ते", "जी."]
    assert all(w.start <= w.end for t in r.turns for w in t.words)


def test_sarvam_discards_words_that_do_not_match_the_turn_text():
    raw = json.loads(json.dumps(SARVAM))
    raw["words"][2]["start"], raw["words"][2]["end"] = 0.7, 0.8
    r = parse_result("f", raw, 4.0, diarized=True, gap_s=0.5)
    assert r.turns[0].words == [] and r.turns[1].words == []


def test_sarvam_channel_file_builds_turns_from_gaps():
    raw = SARVAM | {"diarized_transcript": None}
    r = parse_result("f", raw, 4.0, diarized=False, gap_s=0.5)
    assert [t.text for t in r.turns] == ["नमस्ते जी.", "हाँ बोलिए"]


def test_sarvam_no_words_and_no_diarization_uses_whole_file():
    raw = {"transcript": "hello", "language_code": None}
    r = parse_result("f", raw, 4.0, diarized=True, gap_s=0.5)
    assert len(r.turns) == 1 and r.turns[0].end == 4.0
    assert parse_result("f", {"transcript": ""}, 4.0, diarized=True, gap_s=0.5).turns == []


def test_judge_names_its_model_and_reuses_an_earlier_one(tmp_path, cfg, wav):
    def using(model, earlier=()):
        return cfg.model_copy(update={
            "models": cfg.models.model_copy(update={"gemini": model}),
            "decide": cfg.decide.model_copy(update={"judge_reuse_models": list(earlier)})})
    args = (wav, {"A": "a", "B": "b"}, [])
    assert client(JudgeClient, tmp_path, using("old"), [reply(VERDICT)]).judge(*args).model == "old"
    assert client(JudgeClient, tmp_path, using("new", ["old"]), []).judge(*args).model == "old"
    assert client(JudgeClient, tmp_path, using("new"), [reply(VERDICT)]).judge(*args).model == "new"
    # Both have now answered: the earlier model's verdict still wins.
    assert client(JudgeClient, tmp_path, using("new", ["old"]), []).judge(*args).model == "old"
