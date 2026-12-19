"""Stages 1 to 7. Each reads the previous stage's files and writes its own, so any stage can be rerun alone."""

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx
import soundfile as sf

from . import gnani
from .audio import audio_stats, frame_db
from .cache import Api, ApiFailure, QuotaExhausted
from .config import Config
from .decide import apply_audit, audit_sample, decide
from .export import export
from .gnani import GnaniClient
from .judge import JudgeClient
from .prep import run_prep
from .ratelimit import RateLimiter
from .sarvam import SarvamClient
from .schema import (
    Clip, ClipTranscriptB, Decision, Signals, SourceFile, TurnsFile, read_jsonl, write_jsonl, write_text_atomic,
)
from .segment import cut_clips, segment_turns
from .signals import compute_signals, cps_bounds
from .text import lang_base
from .whisper import WhisperClient

log = logging.getLogger(__name__)
UNAVAILABLE = (QuotaExhausted, ApiFailure)


@dataclass
class Clients:
    sarvam: SarvamClient
    gnani: GnaniClient
    whisper: WhisperClient
    judge: JudgeClient

    def stats(self) -> dict[str, dict[str, int]]:
        return {k: dict(getattr(self, k).api.stats) for k in ("sarvam", "gnani", "whisper", "judge")}


def make_clients(cfg: Config) -> Clients:
    http = httpx.Client()

    def build(cls, service: str, env: str, state: str = "quota.state"):
        limiter = RateLimiter(cfg.limits[service], cfg.paths.cache / service / state)
        return cls(Api(service, cfg.paths.cache, limiter), cfg, os.environ.get(env, ""), http)

    return Clients(
        sarvam=build(SarvamClient, "sarvam", "SARVAM_API_KEY"), gnani=build(GnaniClient, "gnani", "GNANI_API_KEY"),
        whisper=build(WhisperClient, "groq", "GROQ_API_KEY"),
        judge=build(JudgeClient, "gemini", "GEMINI_API_KEY", f"quota-{cfg.models.gemini}.state"),  # limits are per model
    )


def _turns_path(cfg: Config, file_id: str) -> Path:
    return cfg.paths.interim / "turns" / f"{file_id}.json"


def _sources(cfg: Config) -> list[SourceFile]:
    return read_jsonl(cfg.paths.interim / "inventory.jsonl", SourceFile)


def _clips(cfg: Config) -> list[Clip]:
    return read_jsonl(cfg.paths.interim / "clips.jsonl", Clip)


def _transcripts_b(cfg: Config) -> dict[str, ClipTranscriptB]:
    return {t.clip_id: t for t in read_jsonl(cfg.paths.interim / "transcripts_b.jsonl", ClipTranscriptB)}


def stage1_prep(cfg: Config, _: Clients) -> None:
    run_prep(cfg.paths.zip, cfg)


def stage2_sarvam(cfg: Config, clients: Clients) -> None:
    sources, chosen, minutes = _sources(cfg), [], 0.0
    cap = cfg.sarvam.max_minutes
    for s in sorted(sources, key=lambda s: (s.duration, s.file_id)):  # shortest first covers most recordings
        if cap is None or minutes + s.duration / 60 <= cap:
            chosen.append(s)
            minutes += s.duration / 60
    if len(chosen) < len(sources):
        log.warning("sarvam: %d of %d recordings fit in the %.0f minute cap", len(chosen), len(sources), cap)
    shutil.rmtree(cfg.paths.interim / "turns", ignore_errors=True)
    results = clients.sarvam.transcribe_files(chosen)
    for file_id, r in results.items():
        write_text_atomic(_turns_path(cfg, file_id), r.model_dump_json())
    log.info("sarvam: %d recordings in, %d out, %d turns", len(sources), len(results),
             sum(len(r.turns) for r in results.values()))


def stage3_segment(cfg: Config, clients: Clients) -> None:
    out_dir = cfg.paths.interim / "clips"
    shutil.rmtree(out_dir, ignore_errors=True)
    kept, dropped = [], []
    for src in _sources(cfg):
        path = _turns_path(cfg, src.file_id)
        if not path.exists():
            continue
        turns = TurnsFile.model_validate_json(path.read_text(encoding="utf-8"))
        x, sr = sf.read(src.wav_path, dtype="float32")
        k, d = segment_turns(turns.turns, src.file_id, frame_db(x, sr, cfg.audio.frame_ms), src.duration, cfg)
        for c in k + d:
            c.language_sarvam, c.language_prob = turns.language, turns.language_prob
        cut_clips(k, src, out_dir)
        for c in k:
            if c.needs_retranscribe:
                try:
                    t = clients.sarvam.transcribe_clip(Path(c.wav_path))
                    c.text_a, c.language_sarvam = t.text, t.language or c.language_sarvam
                except UNAVAILABLE as e:
                    log.warning("no Transcript A for %s: %s", c.clip_id, e)
        kept += k
        dropped += d
    write_jsonl(cfg.paths.interim / "clips.jsonl", kept)
    write_jsonl(cfg.paths.interim / "dropped.jsonl", dropped)
    log.info("segment: %d clips kept, %d too short", len(kept), len(dropped))


def transcript_b(clip: Clip, clients: Clients) -> ClipTranscriptB:
    """Gnani, or Whisper when Gnani cannot handle the clip."""
    wav, base, errors = Path(clip.wav_path), lang_base(clip.language_sarvam), []
    if base is None or base in gnani.LANGUAGES:
        try:
            return ClipTranscriptB(clip_id=clip.clip_id, b=clients.gnani.transcribe(wav))
        except UNAVAILABLE as e:
            errors.append(f"gnani: {e}")
    try:
        return ClipTranscriptB(clip_id=clip.clip_id, b=clients.whisper.transcribe(wav), error="; ".join(errors) or None)
    except UNAVAILABLE as e:
        errors.append(f"whisper: {e}")
        return ClipTranscriptB(clip_id=clip.clip_id, b=None, error="; ".join(errors))


def stage4_transcript_b(cfg: Config, clients: Clients) -> None:
    clips, out = _clips(cfg), []
    for i, c in enumerate(clips, 1):
        out.append(transcript_b(c, clients))
        if i % 50 == 0:
            log.info("transcript B: %d of %d", i, len(clips))
    write_jsonl(cfg.paths.interim / "transcripts_b.jsonl", out)
    log.info("transcript B: %d clips in, %d transcribed", len(clips), sum(t.b is not None for t in out))


def stage5_signals(cfg: Config, _: Clients) -> None:
    clips, b = _clips(cfg), _transcripts_b(cfg)
    floors, bounds, out = {s.file_id: s.noise_floor_db for s in _sources(cfg)}, cps_bounds(clips, cfg), []
    for c in clips:
        x, sr = sf.read(c.wav_path, dtype="float32")
        out.append(compute_signals(c, b[c.clip_id].b, audio_stats(x, sr, cfg.audio, floors[c.file_id]), bounds, cfg))
    write_jsonl(cfg.paths.interim / "signals.jsonl", out)
    log.info("signals: %d clips, %d with hard flags, %d with soft flags", len(out),
             sum(bool(s.hard_flags) for s in out), sum(bool(s.soft_flags) for s in out))


def stage6_decide(cfg: Config, clients: Clients) -> None:
    clips, b = {c.clip_id: c for c in _clips(cfg)}, _transcripts_b(cfg)
    signals = read_jsonl(cfg.paths.interim / "signals.jsonl", Signals)
    # Closest agreement first, so limited quota goes to the clips most likely to be saved.
    signals.sort(key=lambda s: (s.cer_agreement is None, s.cer_agreement or 0, s.clip_id))
    done: dict[str, Decision] = {}
    for s in signals:
        clip = clips[s.clip_id]
        wav = Path(clip.wav_path)
        done[s.clip_id] = decide(
            clip, b[s.clip_id].b, s, lambda: clients.whisper.transcribe(wav),
            lambda candidates, langs: clients.judge.judge(wav, candidates, langs), cfg)
    agreed = [i for i, d in done.items() if d.transcript_source == "agreement"]
    for clip_id in audit_sample(agreed, cfg):
        clip, tb = clips[clip_id], b[clip_id].b
        candidates = {"A": clip.text_a, "B": tb.text}
        langs = sorted({x for x in (clip.language_sarvam, tb.language) if x})
        try:
            v = clients.judge.judge(Path(clip.wav_path), candidates, langs)
        except UNAVAILABLE as e:
            log.warning("audit of %s skipped: %s", clip_id, e)
            continue
        done[clip_id] = apply_audit(done[clip_id], v, candidates, cfg)
    write_jsonl(cfg.paths.interim / "decisions.jsonl", (done[i] for i in clips))
    counts = {k: sum(d.status == k for d in done.values()) for k in ("accepted", "rejected", "needs_review")}
    log.info("decide: %d clips in, %s", len(clips), counts)


def stage7_export(cfg: Config, clients: Clients) -> None:
    export(
        _sources(cfg), _clips(cfg), read_jsonl(cfg.paths.interim / "dropped.jsonl", Clip), _transcripts_b(cfg),
        {d.clip_id: d for d in read_jsonl(cfg.paths.interim / "decisions.jsonl", Decision)},
        clients.stats(), cfg)


STAGES = [stage1_prep, stage2_sarvam, stage3_segment, stage4_transcript_b, stage5_signals, stage6_decide, stage7_export]


def run_pipeline(cfg: Config, clients: Clients, stage: int | None = None) -> None:
    for i, fn in enumerate(STAGES, 1):
        if stage in (None, i):
            log.info("--- stage %d: %s", i, fn.__name__.split("_", 1)[1])
            fn(cfg, clients)
    log.info("API calls: %s", clients.stats())
