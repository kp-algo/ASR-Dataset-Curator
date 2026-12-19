import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from curate.cache import Api
from curate.sarvam import SarvamClient
from curate.schema import SourceFile

GOOD = {"transcript": "नमस्ते", "language_code": "hi-IN", "diarized_transcript": {"entries": [
    {"transcript": "नमस्ते", "start_time_seconds": 0, "end_time_seconds": 2, "speaker_id": "0"}]}}


class NotFound(Exception):
    status_code = 404


class FakeSdk:
    def __init__(self, output=GOOD, states=("running", "completed"), failed=()):
        self.output, self.states, self.failed = output, list(states), set(failed)
        self.created, self.files = [], {}
        self.speech_to_text_job = NS(create_job=self.create, get_job=self.job)

    def create(self, **params):
        self.created.append(params)
        return self.job(f"job{len(self.created)}")

    def job(self, job_id):
        def status():
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            if isinstance(state, Exception):
                raise state
            return NS(job_state=state)

        def download(output_dir):
            for name in self.files:
                if name not in self.failed:
                    Path(output_dir, f"{name}.json").write_text(json.dumps(self.output))

        return NS(
            job_id=job_id, start=lambda: None, get_status=status, download_outputs=download,
            upload_files=lambda file_paths, timeout: self.files.update({Path(p).name: p for p in file_paths}),
            get_file_results=lambda: {
                "successful": [{"file_name": n} for n in self.files if n not in self.failed],
                "failed": [{"file_name": n, "error_message": "bad audio"} for n in self.failed]})


def source(i, speaker_source="diarization", channel=None):
    return SourceFile(
        file_id=f"f{i}", path="x", wav_path=f"/w/f{i}.wav", sha256=f"sha{i}", duration=2, sample_rate=8000,
        channels=1, codec="pcm", snr_db=20, clipping_ratio=0, speech_ratio=1, noise_floor_db=-60,
        speaker_source=speaker_source, channel=channel)


@pytest.fixture
def make(tmp_path, cfg):
    return lambda sdk: SarvamClient(Api("sarvam", tmp_path, sleep=lambda s: None), cfg, "k", None, sdk)


def pending(tmp_path):
    return list(tmp_path.rglob("pending/*.txt"))


def test_job_then_cache(tmp_path, make):
    sdk = FakeSdk()
    out = make(sdk).transcribe_files([source(1), source(2, "channel", 0)])
    assert set(out) == {"f1", "f2"} and out["f1"].turns[0].text == "नमस्ते"
    assert [p["with_diarization"] for p in sdk.created] == [True, False]
    assert all(p["mode"] == "verbatim" for p in sdk.created)
    again = FakeSdk()
    assert set(make(again).transcribe_files([source(1), source(2, "channel", 0)])) == {"f1", "f2"}
    assert again.created == [] and pending(tmp_path) == []


def test_interrupted_job_is_resumed_not_paid_for_twice(tmp_path, make):
    crash = FakeSdk()
    crash.states = [type("Boom", (Exception,), {})("power cut")]
    with pytest.raises(Exception, match="power cut"):
        make(crash).transcribe_files([source(1)])
    assert len(pending(tmp_path)) == 1
    sdk = FakeSdk(states=["completed"])
    sdk.files = {"f1.wav": "/w/f1.wav"}
    assert set(make(sdk).transcribe_files([source(1)])) == {"f1"}
    assert sdk.created == []


def test_expired_job_does_not_block_later_runs(tmp_path, make):
    crash = FakeSdk(states=[NotFound("gone")])
    assert make(crash).transcribe_files([source(1)]) == {}
    assert pending(tmp_path) == []


def test_failed_file_left_out(make):
    assert set(make(FakeSdk(failed=["f2.wav"])).transcribe_files([source(1), source(2)])) == {"f1"}


def test_malformed_output_is_not_cached(tmp_path, make):
    bad = {"transcript": "x", "diarized_transcript": {"entries": [{"oops": 1}]}}
    assert make(FakeSdk(output=bad)).transcribe_files([source(1)]) == {}
    assert set(make(FakeSdk()).transcribe_files([source(1)])) == {"f1"}


def test_crash_while_saving_results_keeps_the_job(tmp_path, make, monkeypatch):
    client = make(FakeSdk())
    monkeypatch.setattr(client.api, "put", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        client.transcribe_files([source(1)])
    assert len(pending(tmp_path)) == 1
