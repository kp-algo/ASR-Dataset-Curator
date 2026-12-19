"""Data that passes between stages. Each stage writes these to disk and the next reads them."""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["accepted", "rejected", "needs_review"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceFile(Model):
    file_id: str
    path: str
    wav_path: str
    sha256: str
    duration: float
    sample_rate: int
    channels: int
    codec: str
    snr_db: float
    clipping_ratio: float
    speech_ratio: float
    noise_floor_db: float
    speaker_source: Literal["channel", "diarization"]
    channel: int | None = None


class Word(Model):
    text: str
    start: float
    end: float


class Turn(Model):
    speaker: str
    start: float
    end: float
    text: str
    words: list[Word] = []


class TurnsFile(Model):
    file_id: str
    language: str | None
    language_prob: float | None
    turns: list[Turn]


class Clip(Model):
    clip_id: str
    file_id: str
    speaker_id: str
    start: float  # padded cut points
    end: float
    core_start: float  # speech without padding
    core_end: float
    text_a: str
    words: list[Word] = []
    language_sarvam: str | None = None
    language_prob: float | None = None
    overlap_ratio: float = 0
    overlap_flag: bool = False
    needs_retranscribe: bool = False
    wav_path: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


class Transcript(Model):
    text: str
    language: str | None = None
    source: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    truncated: bool = False


class ClipTranscriptB(Model):
    clip_id: str
    b: Transcript | None
    error: str | None = None


class Signals(Model):
    clip_id: str
    cer_agreement: float | None
    lid_agree: bool | None
    script_ok: bool
    whisper_conf: float | None
    repetition: bool
    chars_per_sec: float
    coverage: float | None
    text_on_silence: bool
    snr_db: float
    clipping_ratio: float
    speech_ratio: float
    soft_flags: list[str] = []
    hard_flags: list[str] = []


class JudgeResult(Model):
    verdict: Literal["A", "B", "C", "corrected", "unusable"]
    transcript: str
    language: str
    confidence: float = Field(ge=0, le=1)
    issues: list[str]
    model: str = ""


class Decision(Model):
    clip_id: str
    status: Status
    transcript: str = ""
    transcript_source: str | None = None
    language: str | None = None
    reject_reasons: list[str] = []
    judge_verdict: str | None = None
    judge_confidence: float | None = None
    transcript_judge: str | None = None
    whisper: Transcript | None = None
    signals: Signals
    judge_review_required: bool = False
    judge_result: JudgeResult | None = None  # None while required means the judge has not seen it yet
    audited: bool = False
    audit_agrees: bool | None = None


class ManifestRow(Model):
    clip_id: str
    audio_path: str | None
    source_file: str
    source_sha256: str
    start: float
    end: float
    duration: float
    sample_rate: int
    channels: int
    snr_db: float | None
    clipping_ratio: float | None
    overlap_flag: bool
    speaker_id: str
    speaker_source: str
    language: str | None
    language_sarvam: str | None
    language_gnani: str | None
    language_whisper: str | None
    lid_agree: bool | None
    is_code_mixed: bool
    transcript: str
    transcript_sarvam: str
    transcript_gnani: str | None
    transcript_whisper: str | None
    transcript_judge: str | None
    transcript_source: str | None
    transcript_b_source: str | None
    cer_agreement: float | None
    whisper_conf: float | None
    chars_per_sec: float | None
    coverage: float | None
    quality_flags: list[str]
    quality_score: float
    status: Status
    reject_reasons: list[str]
    judge_verdict: str | None
    judge_confidence: float | None
    judge_review_required: bool
    judge_result: JudgeResult | None
    needs_review: bool
    pipeline_version: str
    models: dict[str, str]
    processed_at: str


M = TypeVar("M", bound=BaseModel)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    write_text_atomic(path, "".join(r.model_dump_json() + "\n" for r in rows))


def read_jsonl(path: Path, model: type[M]) -> list[M]:
    with open(path, encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]
