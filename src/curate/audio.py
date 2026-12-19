"""Audio measurements. Pure functions on float arrays in [-1, 1]."""

from typing import NamedTuple

import numpy as np

from .config import AudioCfg

FLOOR_DB = -120.0


class AudioStats(NamedTuple):
    snr_db: float
    clipping_ratio: float
    speech_ratio: float
    noise_floor_db: float


def frame_db(x: np.ndarray, sr: int, frame_ms: int) -> np.ndarray:
    """Level of each frame in dBFS, never below FLOOR_DB."""
    n = int(sr * frame_ms / 1000)
    count = len(x) // n
    if count == 0:
        return np.zeros(0)
    power = np.mean(np.square(x[: count * n].reshape(count, n), dtype=np.float64), axis=1)
    return 10 * np.log10(np.maximum(power, 10 ** (FLOOR_DB / 10)))


def audio_stats(x: np.ndarray, sr: int, cfg: AudioCfg, noise_floor_db: float | None = None) -> AudioStats:
    """Pass the whole file's noise floor when measuring a clip: a clip with no pauses has none of its own."""
    db = frame_db(x, sr, cfg.frame_ms)
    if len(db) == 0:
        return AudioStats(0.0, 0.0, 0.0, FLOOR_DB)
    k = max(1, len(db) // 10)
    ranked = np.sort(db)
    power = 10 ** (ranked / 10)
    snr = 10 * np.log10(power[-k:].mean() / power[:k].mean())
    own_floor = float(np.percentile(db, 10))
    floor = own_floor if noise_floor_db is None else noise_floor_db
    threshold = max(floor + cfg.speech_above_floor_db, cfg.speech_min_dbfs)
    return AudioStats(
        snr_db=float(snr),
        clipping_ratio=float(np.mean(np.abs(x) >= cfg.clip_level)),
        speech_ratio=float(np.mean(db > threshold)),
        noise_floor_db=own_floor,
    )


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.sqrt((a @ a) * (b @ b)))
    return float(a @ b) / norm if norm > 0 else 1.0


def is_split_stereo(x: np.ndarray, sr: int, cfg: AudioCfg) -> bool:
    """True when each channel holds a different speaker.

    Waveform correlation alone is not enough: two microphones in one room are out of phase but
    get loud together, so the loudness curves must differ too.
    """
    left, right = x[:, 0], x[:, 1]
    levels = [frame_db(c, sr, cfg.frame_ms) for c in (left, right)]
    if any(len(v) == 0 or audio_stats(c, sr, cfg).speech_ratio < 0.02 for v, c in zip(levels, (left, right))):
        return False
    return (
        abs(_correlation(left, right)) < cfg.stereo_max_correlation
        and _correlation(*levels) < cfg.stereo_max_correlation
    )
