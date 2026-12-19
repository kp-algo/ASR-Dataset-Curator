"""Stage 7: write the dataset, manifests and report."""

import csv
import json
import logging
import platform
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from .config import Config
from .schema import Clip, ClipTranscriptB, Decision, ManifestRow, Signals, SourceFile, write_jsonl, write_text_atomic
from .text import lang_base, other_script_ratio

log = logging.getLogger(__name__)
REVIEW_FIELDS = ["clip_id", "audio_path", "language", "duration", "reasons", "quality_flags", "cer_agreement",
                 "transcript_sarvam", "transcript_gnani", "transcript_whisper", "transcript_judge", "judge_verdict",
                 "judge_review_required", "judge_result"]


def quality_score(s: Signals, cfg: Config) -> float:
    """Rough 0 to 1 score for sorting. Decisions never use it."""
    parts = [min(max(s.snr_db, 0) / 30, 1)]
    if s.cer_agreement is not None:
        parts.append(1 - min(s.cer_agreement / cfg.decide.cer_reject, 1))
    if s.whisper_conf is not None:
        parts.append(s.whisper_conf)
    return round(max(0.0, sum(parts) / len(parts) - 0.1 * len(s.soft_flags)), 4)


def build_row(
    clip: Clip, src: SourceFile, tb: ClipTranscriptB | None, d: Decision | None, cfg: Config, now: str
) -> ManifestRow:
    b, s = tb.b if tb else None, d.signals if d else None
    whisper = (d.whisper if d else None) or (b if b and b.source == "whisper" else None)
    gnani = b if b and b.source == "gnani" else None
    status = d.status if d else "rejected"
    language = d.language if d else clip.language_sarvam
    text = d.transcript if d else ""
    mixed = other_script_ratio(text or clip.text_a, language) > cfg.signals.code_mix_ratio
    if mixed and lang_base(language) != "en":
        language = f"{lang_base(language)}-en"
    audio = None if status == "rejected" else f"clips/{language or 'unknown'}/{clip.clip_id}.wav"
    return ManifestRow(
        clip_id=clip.clip_id, audio_path=audio, source_file=Path(src.path).name, source_sha256=src.sha256,
        start=round(clip.start, 3), end=round(clip.end, 3), duration=round(clip.duration, 3),
        sample_rate=cfg.audio.sample_rate, channels=1,
        snr_db=round(s.snr_db, 2) if s else None, clipping_ratio=round(s.clipping_ratio, 6) if s else None,
        overlap_flag=clip.overlap_flag, speaker_id=clip.speaker_id, speaker_source=src.speaker_source,
        language=language, language_sarvam=clip.language_sarvam, language_gnani=gnani.language if gnani else None,
        language_whisper=whisper.language if whisper else None, lid_agree=s.lid_agree if s else None,
        is_code_mixed=mixed, transcript=text, transcript_sarvam=clip.text_a,
        transcript_gnani=gnani.text if gnani else None, transcript_whisper=whisper.text if whisper else None,
        transcript_judge=d.transcript_judge if d else None, transcript_source=d.transcript_source if d else None,
        transcript_b_source=b.source if b else None, cer_agreement=s.cer_agreement if s else None,
        whisper_conf=s.whisper_conf if s else None, chars_per_sec=round(s.chars_per_sec, 2) if s else None,
        coverage=s.coverage if s else None, quality_flags=s.hard_flags + s.soft_flags if s else ["too_short"],
        quality_score=quality_score(s, cfg) if s else 0, status=status,
        reject_reasons=d.reject_reasons if d else ["too_short"],
        judge_verdict=d.judge_verdict if d else None, judge_confidence=d.judge_confidence if d else None,
        judge_review_required=d.judge_review_required if d else False, judge_result=d.judge_result if d else None,
        needs_review=status == "needs_review", pipeline_version=cfg.pipeline_version,
        models=cfg.models.model_dump(), processed_at=now,
    )


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _amount(rows: list[ManifestRow]) -> str:
    return f"{len(rows)} ({sum(r.duration for r in rows) / 60:.1f} min)"


def render_report(
    rows: list[ManifestRow], sources: list[SourceFile], decisions: dict[str, Decision], cfg: Config, done: set[str]
) -> str:
    by_status = {s: [r for r in rows if r.status == s] for s in ("accepted", "needs_review", "rejected")}
    langs = sorted({r.language or "unknown" for r in rows})
    total = sum(s.duration for s in sources) / 60
    missing = [s for s in sources if s.file_id not in done]
    parts = [
        "# Dataset report",
        f"{len(sources)} recordings, {total:.1f} minutes of audio, {len(rows)} clips.",
        "## Clips by status and language",
        _table(["Language", "Accepted", "Needs review", "Rejected"],
               [[x, *(_amount([r for r in rs if (r.language or "unknown") == x]) for rs in by_status.values())]
                for x in langs] + [["**All**", *(_amount(rs) for rs in by_status.values())]]),
    ]
    if missing:
        parts += ["## Recordings not processed",
                  "These have no Sarvam transcript because of the minutes cap or an API failure. "
                  "The dataset is a subset without them.",
                  _table(["Recording", "Minutes"], [[s.file_id, f"{s.duration / 60:.1f}"] for s in missing])]
    judges = Counter((r.judge_result.model, r.status) for r in rows if r.judge_result and r.judge_review_required)
    waiting = sum(r.judge_review_required and not r.judge_result for r in rows)
    parts += ["## Clips that needed the judge",
              _table(["Judge model", "Accepted", "Needs review", "Rejected"],
                     [[m, *(judges[m, s] for s in by_status)] for m in sorted({m for m, _ in judges})]
                     + [["Not checked yet", 0, waiting, 0]])]
    sources_used = Counter(r.transcript_source for r in by_status["accepted"])
    parts += ["## How accepted transcripts were chosen",
              _table(["Source", "Clips"], [list(x) for x in sources_used.most_common()])]
    for title, status in (("Reject reasons", "rejected"), ("Review reasons", "needs_review")):
        reasons = Counter(x for r in by_status[status] for x in r.reject_reasons)
        parts += [f"## {title}", _table(["Reason", "Clips"], [list(x) for x in reasons.most_common()])]

    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.transcript_b_source == "gnani" and r.cer_agreement is not None:
            groups[lang_base(r.language_sarvam) or "unknown"].append(r.cer_agreement)
    limit = cfg.decide.cer_accept
    parts += ["## Sarvam and Gnani agreement by language",
              _table(["Language", "Clips", "Median CER", f"Share with CER ≤ {limit}"],
                     [[k, len(v), f"{median(v):.3f}", f"{sum(c <= limit for c in v) / len(v):.0%}"]
                      for k, v in sorted(groups.items())])]

    audited = [d for d in decisions.values() if d.audited]
    wrong = sum(not d.audit_agrees for d in audited)
    parts += ["## Audit of auto-accepted clips",
              f"The judge checked {len(audited)} clips and disputed {wrong} "
              f"({wrong / len(audited):.0%}). This is the estimated error rate of clips accepted by agreement. "
              f"The judge was {cfg.models.gemini}: a lenient judge understates the rate, and the sample is small." if audited else "No clips were audited."]
    calibration = cfg.paths.interim / "calibration.json"
    if calibration.exists():
        c = json.loads(calibration.read_text())
        parts += ["## Calibration",
                  f"{c['labels']} hand-labelled clips. A CER threshold of {c['threshold']:.3f} gives precision "
                  f"{c['precision']:.2f} and recall {c['recall']:.2f}, measured on the same clips used to choose it."]
    else:
        parts += ["## Calibration", "Not done. Thresholds are starting guesses."]
    parts += ["## Thresholds", "```json\n" + json.dumps(
        {k: getattr(cfg, k).model_dump() for k in ("segment", "signals", "decide")}, indent=2) + "\n```"]
    return "\n\n".join(parts) + "\n"


def export(
    sources: list[SourceFile], clips: list[Clip], dropped: list[Clip], transcripts_b: dict[str, ClipTranscriptB],
    decisions: dict[str, Decision], api_stats: dict, cfg: Config,
) -> list[ManifestRow]:
    out, now = cfg.paths.dataset, datetime.now(UTC).isoformat(timespec="seconds")
    by_id = {s.file_id: s for s in sources}
    rows, wavs = [], {c.clip_id: c.wav_path for c in clips}
    for c in sorted(clips + dropped, key=lambda c: (c.file_id, c.start, c.clip_id)):
        rows.append(build_row(c, by_id[c.file_id], transcripts_b.get(c.clip_id), decisions.get(c.clip_id), cfg, now))

    shutil.rmtree(out / "clips", ignore_errors=True)
    for r in rows:
        if r.audio_path:
            (out / r.audio_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wavs[r.clip_id], out / r.audio_path)
    write_jsonl(out / "manifest.jsonl", rows)
    train = [
        {"audio": r.audio_path, "transcript": r.transcript, "language": r.language, "duration": r.duration,
         "sample_rate": r.sample_rate, "speaker_id": r.speaker_id, "is_code_mixed": r.is_code_mixed,
         "quality_score": r.quality_score, "judge_review_required": r.judge_review_required,
         "judge_result": r.judge_result.model_dump() if r.judge_result else None, "clip_id": r.clip_id}
        for r in rows if r.status == "accepted"
    ]
    write_text_atomic(out / "train.jsonl", "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in train))
    with open(out / "review_queue.csv", "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Indic text
        w = csv.DictWriter(f, REVIEW_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if r.needs_review:
                w.writerow(r.model_dump() | {
                    "reasons": "; ".join(r.reject_reasons), "quality_flags": "; ".join(r.quality_flags),
                    "judge_result": json.dumps(r.judge_result.model_dump(), ensure_ascii=False) if r.judge_result else ""})
    write_text_atomic(out / "report.md", render_report(rows, sources, decisions, cfg, {c.file_id for c in clips + dropped}))
    write_text_atomic(out / "run_config.json", json.dumps({
        "pipeline_version": cfg.pipeline_version, "processed_at": now, "python": platform.python_version(),
        "models": cfg.models.model_dump(), "api_limits": {k: v.model_dump() for k, v in cfg.limits.items()},
        "api_usage": api_stats, "config": cfg.model_dump(mode="json"),
    }, indent=2) + "\n")
    log.info("export: %d clips in manifest, %d in train", len(rows), len(train))
    return rows
