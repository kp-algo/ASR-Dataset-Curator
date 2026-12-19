import io
import shutil
import zipfile

import numpy as np
import pytest
import soundfile as sf

from conftest import SR, bursts
from curate.prep import run_prep
from curate.schema import SourceFile, read_jsonl

pytestmark = pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffmpeg is not installed")


def wav_bytes(x, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV")
    return buf.getvalue()


def prep(tmp_path, cfg, entries):
    z = tmp_path / "s.zip"
    with zipfile.ZipFile(z, "w") as f:
        for name, data in entries.items():
            f.writestr(name, data)
    paths = cfg.paths.model_copy(update={"raw": tmp_path / "raw", "interim": tmp_path / "interim"})
    cfg = cfg.model_copy(update={"paths": paths})
    return run_prep(z, cfg), cfg


def test_zip_skips_everything_but_valid_audio(tmp_path, cfg):
    files, cfg = prep(tmp_path, cfg, {
        "a/हिन्दी call.wav": wav_bytes(bursts(3)),
        "__MACOSX/a/._call.wav": b"junk",
        "readme.txt": b"hello",
        "broken.wav": b"RIFFnope",
        "empty.wav": b"",
        "z_copy.wav": wav_bytes(bursts(3)),
    })
    assert len(files) == 1
    assert files[0].path.endswith("हिन्दी call.wav")
    assert files[0].speaker_source == "diarization"
    assert read_jsonl(cfg.paths.interim / "inventory.jsonl", SourceFile) == files


def test_zip_slip_rejected(tmp_path, cfg):
    files, _ = prep(tmp_path, cfg, {"../evil.wav": wav_bytes(bursts(3))})
    assert files == []
    assert not (tmp_path / "evil.wav").exists()


def test_converts_to_16k_mono_pcm16(tmp_path, cfg):
    files, _ = prep(tmp_path, cfg, {"x.wav": wav_bytes(bursts(3), 8000)})
    info = sf.info(files[0].wav_path)
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert files[0].sample_rate == 8000
    assert files[0].duration == pytest.approx(6, abs=0.1)


def test_separate_speakers_on_stereo_become_two_files(tmp_path, cfg):
    x = np.stack([bursts(10, seed=1), bursts(10, seed=2, phase=1)], axis=1)
    files, _ = prep(tmp_path, cfg, {"call.wav": wav_bytes(x)})
    assert [f.channel for f in files] == [0, 1]
    assert files[0].file_id.endswith("_ch0") and files[1].file_id.endswith("_ch1")
    assert files[0].sha256 == files[1].sha256
    left, _ = sf.read(files[0].wav_path)
    assert np.abs(left[:SR]).mean() > 10 * np.abs(left[SR + 400 : 2 * SR - 400]).mean()
