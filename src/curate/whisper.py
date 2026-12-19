"""Transcript C: Whisper large-v3 on Groq. Used for votes and as the fallback Transcript B."""

from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from .cache import Api, AuthError, sha256_bytes
from .config import Config
from .schema import Transcript
from .text import lang_base

URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def parse(raw: dict) -> Transcript:
    segments = raw.get("segments") or []
    weights = [max(s["end"] - s["start"], 0.01) for s in segments]

    def mean(field: str) -> float | None:
        return float(np.average([s[field] for s in segments], weights=weights)) if segments else None

    base = lang_base(raw.get("language"))
    return Transcript(
        text=raw["text"].strip(), language=f"{base}-IN" if base else None, source="whisper",
        avg_logprob=mean("avg_logprob"), no_speech_prob=mean("no_speech_prob"),
        compression_ratio=max((s["compression_ratio"] for s in segments), default=None),
    )


class WhisperClient:
    def __init__(self, api: Api, cfg: Config, key: str, http: httpx.Client):
        self.api, self.cfg, self.key, self.http = api, cfg, key, http

    def transcribe(self, wav: Path) -> Transcript:
        data, model = wav.read_bytes(), self.cfg.models.whisper
        params = {"response_format": "verbose_json", "temperature": "0"}

        def fn() -> dict:
            if not self.key:
                raise AuthError("GROQ_API_KEY is not set")
            r = self.http.post(
                URL, headers={"Authorization": f"Bearer {self.key}"}, data={"model": model, **params},
                files={"file": (wav.name, data, "audio/wav")}, timeout=120)
            r.raise_for_status()
            return r.json()

        seconds = sf.info(wav).duration
        return parse(self.api.call(sha256_bytes(data), model, params, fn, audio_s=seconds, validate=parse))
