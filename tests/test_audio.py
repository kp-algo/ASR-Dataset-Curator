import math

import numpy as np

from conftest import SR, bursts, tone
from curate.audio import audio_stats, is_split_stereo


def test_silence_gives_finite_stats(cfg):
    for x in (np.zeros(SR), np.zeros(0), np.full(SR, 0.2)):
        s = audio_stats(x, SR, cfg.audio)
        assert all(math.isfinite(v) for v in (s.snr_db, s.clipping_ratio, s.speech_ratio, s.noise_floor_db))
    assert audio_stats(np.zeros(SR), SR, cfg.audio).speech_ratio == 0


def test_snr_orders_clean_above_noisy(cfg):
    clean = audio_stats(bursts(6, noise=0.001), SR, cfg.audio).snr_db
    noisy = audio_stats(bursts(6, noise=0.1), SR, cfg.audio).snr_db
    assert clean > noisy + 10


def test_speech_ratio_is_about_half_for_bursts(cfg):
    assert 0.4 < audio_stats(bursts(10), SR, cfg.audio).speech_ratio < 0.6


def test_file_noise_floor_finds_speech_in_pauseless_clip(cfg):
    x = tone(2)
    assert audio_stats(x, SR, cfg.audio).speech_ratio == 0
    assert audio_stats(x, SR, cfg.audio, noise_floor_db=-60).speech_ratio == 1


def test_full_scale_square_wave_is_clipped(cfg):
    assert audio_stats(np.sign(tone(1)), SR, cfg.audio).clipping_ratio > 0.9


def test_alternating_channels_split(cfg):
    x = np.stack([bursts(10, seed=1), bursts(10, seed=2, phase=1)], axis=1)
    assert is_split_stereo(x, SR, cfg.audio)


def test_dual_mono_not_split(cfg):
    a = bursts(10)
    assert not is_split_stereo(np.stack([a, a * 0.8], axis=1), SR, cfg.audio)


def test_delayed_copy_not_split(cfg):
    a = bursts(10)
    assert not is_split_stereo(np.stack([a, np.roll(a, 18)], axis=1), SR, cfg.audio)


def test_silent_channel_not_split(cfg):
    a = bursts(10)
    assert not is_split_stereo(np.stack([a, np.zeros_like(a)], axis=1), SR, cfg.audio)
