"""Typed view of config.yaml. Unknown keys fail loudly so a typo cannot silently use a default."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(Strict):
    zip: Path
    raw: Path
    interim: Path
    cache: Path
    dataset: Path


class Models(Strict):
    sarvam: str
    gnani: str
    whisper: str
    gemini: str


class Limits(Strict):
    rps: float | None = None
    rpm: int | None = None
    rpd: int | None = None
    audio_s_per_hour: float | None = None
    audio_s_per_day: float | None = None
    min_billed_s: float = 0


class SarvamCfg(Strict):
    max_minutes: float | None
    job_timeout_s: int
    files_per_job: int


class AudioCfg(Strict):
    sample_rate: int
    frame_ms: int
    speech_above_floor_db: float
    speech_min_dbfs: float
    clip_level: float
    stereo_max_correlation: float


class SegmentCfg(Strict):
    overlap_trim_s: float
    merge_gap_s: float
    max_clip_s: float
    min_clip_s: float
    pad_s: float
    heavy_overlap_ratio: float


class SignalsCfg(Strict):
    snr_reject_db: float
    snr_soft_db: float
    clipping_soft: float
    speech_ratio_min: float
    coverage_min: float
    mad_k: float
    mad_min_clips: int
    mad_floor_ratio: float
    code_mix_ratio: float
    script_min_share: float
    repeat_ngram: int
    repeat_count: int
    compression_ratio_max: float


class DecideCfg(Strict):
    cer_accept: float
    cer_reject: float
    low_conf: float
    no_speech_max: float
    judge_conf: float
    corrected_cer: float
    audit_fraction: float
    max_soft_flags_for_vote: int
    judge_reuse_models: list[str]
    overlap_blind_judges: list[str]
    human_check_flags: list[str]
    human_check_flags_if_agree: list[str]


class Config(Strict):
    pipeline_version: str
    seed: int
    paths: Paths
    models: Models
    limits: dict[str, Limits]
    sarvam: SarvamCfg
    audio: AudioCfg
    segment: SegmentCfg
    signals: SignalsCfg
    decide: DecideCfg


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
