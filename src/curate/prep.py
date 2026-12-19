"""Stage 1: unzip, inventory, convert to 16 kHz mono PCM and measure each recording."""

import json
import logging
import re
import subprocess
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

import soundfile as sf

from .audio import audio_stats, is_split_stereo
from .cache import sha256_file
from .config import Config
from .schema import SourceFile, write_jsonl

log = logging.getLogger(__name__)


def extract(zip_path: Path, dest: Path) -> list[Path]:
    """Extract regular files, skipping OS metadata and any path that would leave `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    root, out = dest.resolve(), []
    with zipfile.ZipFile(zip_path) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or "__MACOSX" in parts or parts[-1].startswith("."):
                continue
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(root):
                log.warning("skipped unsafe path in zip: %s", info.filename)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            out.append(target)
    return out


def probe(path: Path) -> dict | None:
    """First audio stream's properties, or None if ffprobe finds no usable audio."""
    cmd = ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams",
           "-select_streams", "a", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    streams = json.loads(r.stdout or "{}").get("streams") or []
    if not streams or not int(streams[0].get("channels", 0)):
        return None
    s = streams[0]
    return {"sample_rate": int(s["sample_rate"]), "channels": int(s["channels"]), "codec": s["codec_name"]}


def convert(src: Path, dst: Path, sr: int, args: list[str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0", *args,
           "-ar", str(sr), "-c:a", "pcm_s16le",
           "-fflags", "+bitexact", "-flags:a", "+bitexact", str(dst)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def make_file_id(path: Path, sha: str) -> str:
    ascii_stem = unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_stem.lower()).strip("-")[:40]
    return f"{slug or 'audio'}_{sha[:8]}"


def prepare_file(path: Path, cfg: Config) -> list[SourceFile]:
    info = probe(path)
    if info is None:
        log.warning("skipped, no readable audio: %s", path.name)
        return []
    sha, sr = sha256_file(path), cfg.audio.sample_rate
    base, wavs = make_file_id(path, sha), cfg.paths.interim / "wav"
    jobs: list[tuple[str, int | None, list[str]]] = [(base, None, ["-ac", "1"])]
    if info["channels"] == 2:
        stereo = wavs / f"{base}.stereo.wav"
        convert(path, stereo, sr, [])
        x, _ = sf.read(stereo, dtype="float32")
        stereo.unlink()
        if is_split_stereo(x, sr, cfg.audio):
            jobs = [(f"{base}_ch{c}", c, ["-af", f"pan=mono|c0=c{c}"]) for c in (0, 1)]
    out = []
    for file_id, channel, args in jobs:
        wav = wavs / f"{file_id}.wav"
        convert(path, wav, sr, args)
        x, _ = sf.read(wav, dtype="float32")
        if len(x) == 0:
            log.warning("skipped, zero-length audio: %s", path.name)
            continue
        out.append(SourceFile(
            file_id=file_id, path=str(path), wav_path=str(wav), sha256=sha, duration=len(x) / sr,
            speaker_source="diarization" if channel is None else "channel", channel=channel,
            **info, **audio_stats(x, sr, cfg.audio)._asdict(),
        ))
    return out


def run_prep(zip_path: Path, cfg: Config) -> list[SourceFile]:
    files: list[SourceFile] = []
    seen: dict[str, Path] = {}
    candidates = extract(zip_path, cfg.paths.raw)
    for path in candidates:
        sha = sha256_file(path)
        if sha in seen:
            log.warning("skipped duplicate: %s is identical to %s", path.name, seen[sha].name)
            continue
        seen[sha] = path
        try:
            files += prepare_file(path, cfg)
        except subprocess.CalledProcessError as e:
            log.warning("skipped, ffmpeg failed on %s: %s", path.name, e.stderr[:300])
    write_jsonl(cfg.paths.interim / "inventory.jsonl", files)
    log.info("prep: %d candidate files in, %d recordings out, %.1f minutes",
             len(candidates), len(files), sum(f.duration for f in files) / 60)
    return files
