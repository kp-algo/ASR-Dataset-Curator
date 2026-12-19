import numpy as np
import pytest

from curate.config import load_config

SR = 16000


@pytest.fixture
def cfg():
    return load_config("config.yaml")


def tone(seconds, freq=220.0, amp=0.3, sr=SR):
    return amp * np.sin(2 * np.pi * freq * np.arange(int(seconds * sr)) / sr)


def bursts(seconds, noise=0.001, seed=0, phase=0.0):
    """Speech-like audio: 1 s of tone, then 1 s of near silence, repeating."""
    t = np.arange(int(seconds * SR)) / SR
    on = ((t + phase) % 2) < 1
    return tone(seconds) * on + np.random.default_rng(seed).normal(0, noise, len(t))
