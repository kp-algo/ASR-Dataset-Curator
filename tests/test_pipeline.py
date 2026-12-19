import csv
import json
import shutil
import zipfile
from collections import Counter

import pytest
import soundfile as sf

from conftest import SR, bursts
from curate.cache import QuotaExhausted
from curate.pipeline import Clients, run_pipeline
from curate.schema import Turn, TurnsFile
from factories import tr, verdict

pytestmark = pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffmpeg is not installed")
GOOD, BAD = "मेरा नाम राम है", "कल बारिश होगी शायद"


class Fake:
    """One object standing in for all four services. Clip k of each recording starts at 4k seconds."""

    def __init__(self, judge_error=None):
        self.n, self.judge_error, self.api = Counter(), judge_error, type("A", (), {"stats": Counter()})()

    def transcribe_files(self, sources):
        self.n["sarvam"] += 1
        return {s.file_id: TurnsFile(file_id=s.file_id, language="hi-IN", language_prob=0.9, turns=[
            Turn(speaker="0", start=0, end=3, text=GOOD), Turn(speaker="1", start=4, end=7, text=GOOD),
            Turn(speaker="0", start=8, end=11, text=GOOD + " my account number"), Turn(speaker="1", start=12, end=12.4, text="हाँ"),
        ]) for s in sources}

    def transcribe_clip(self, wav):
        raise AssertionError("no long turns here")

    def transcribe(self, wav):
        self.n["gnani"] += 1
        return tr(BAD if "_4000" in wav.name else GOOD + (" my account number" if "_8000" in wav.name else ""))


class FakeWhisper:
    api = type("A", (), {"stats": Counter()})()

    def transcribe(self, wav):
        raise QuotaExhausted("daily")


class FakeJudge(Fake):
    def judge(self, wav, candidates, languages):
        self.n["judge"] += 1
        if self.judge_error:
            raise self.judge_error
        return verdict("B" if "_4000" in wav.name else "A")


@pytest.fixture
def project(tmp_path, cfg):
    z = tmp_path / "s.zip"
    with zipfile.ZipFile(z, "w") as f:
        for i in range(2):
            sf.write(tmp_path / "t.wav", bursts(14, seed=i), SR)
            f.write(tmp_path / "t.wav", f"call{i}.wav")
    paths = {k: tmp_path / k for k in ("raw", "interim", "cache", "dataset")} | {"zip": z}
    return cfg.model_copy(update={"paths": cfg.paths.model_copy(update=paths)})


def clients(**kw):
    f = Fake()
    return Clients(sarvam=f, gnani=f, whisper=FakeWhisper(), judge=FakeJudge(**kw))


def manifest(cfg):
    return [json.loads(x) for x in open(cfg.paths.dataset / "manifest.jsonl", encoding="utf-8")]


def test_end_to_end(project):
    run_pipeline(project, clients())
    rows, out = manifest(project), project.paths.dataset
    assert len(rows) == 8  # dropped clips included
    assert Counter(r["status"] for r in rows) == {"accepted": 6, "rejected": 2}
    assert all(r["reject_reasons"] for r in rows if r["status"] == "rejected")
    assert {r["transcript_source"] for r in rows if r["start"] > 3 and r["start"] < 5} == {"judge"}
    mixed = [r for r in rows if r["is_code_mixed"]]
    assert len(mixed) == 2 and mixed[0]["language"] == "hi-en"
    train = [json.loads(x) for x in open(out / "train.jsonl", encoding="utf-8")]
    assert len(train) == 6
    for r in train:
        info = sf.info(out / r["audio"])
        assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
        assert r["transcript"]
    assert "Accepted" in (out / "report.md").read_text()


def test_rerun_is_identical(project):
    run_pipeline(project, clients())
    first = manifest(project)
    run_pipeline(project, clients())
    strip = lambda rows: [{k: v for k, v in r.items() if k != "processed_at"} for r in rows]
    assert strip(manifest(project)) == strip(first)


def test_quota_shortfall_lands_in_review_queue(project):
    run_pipeline(project, clients(judge_error=QuotaExhausted("daily")))
    with open(project.paths.dataset / "review_queue.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # The disputed clip, and the code-mixed one whose speaking rate is flagged, for each recording.
    assert [r["clip_id"].rsplit("_", 1)[1] for r in rows] == ["4000", "8000"] * 2
    assert rows[0]["transcript_sarvam"] == GOOD and rows[0]["transcript_gnani"] == BAD
    assert rows[0]["reasons"] == "judge_unavailable"
    assert (project.paths.dataset / rows[0]["audio_path"]).exists()
    assert "judge_unavailable" in (project.paths.dataset / "report.md").read_text()


def test_run_config_has_no_secrets(project, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sekret-value")
    run_pipeline(project, clients())
    text = (project.paths.dataset / "run_config.json").read_text()
    assert "sekret-value" not in text
    assert json.loads(text)["config"]["decide"]["cer_accept"] == 0.10


def test_single_stage_uses_saved_outputs(project):
    run_pipeline(project, clients())
    c = clients()
    run_pipeline(project, c, stage=5)
    assert not c.sarvam.n and not c.judge.n


def test_minutes_cap_is_reported(project):
    capped = project.model_copy(update={"sarvam": project.sarvam.model_copy(update={"max_minutes": 0.3})})
    run_pipeline(capped, clients())
    assert len({r["source_file"] for r in manifest(project)}) == 1
    assert "Recordings not processed" in (project.paths.dataset / "report.md").read_text()


def test_judge_columns_in_every_output(project):
    run_pipeline(project, clients())
    rows = manifest(project)
    judged = [r for r in rows if r["judge_review_required"]]
    assert judged and all(r["judge_result"]["verdict"] in "AB" for r in judged)
    assert set(judged[0]["judge_result"]) == {"model", "verdict", "transcript", "language", "confidence", "issues"}
    assert "Clips that needed the judge" in (project.paths.dataset / "report.md").read_text()
    train = [json.loads(x) for x in open(project.paths.dataset / "train.jsonl", encoding="utf-8")]
    assert all({"judge_review_required", "judge_result"} <= set(t) for t in train)
    run_pipeline(project, clients(judge_error=QuotaExhausted("daily")))
    with open(project.paths.dataset / "review_queue.csv", encoding="utf-8-sig", newline="") as f:
        waiting = next(csv.DictReader(f))
    assert waiting["judge_review_required"] == "True" and waiting["judge_result"] == ""
