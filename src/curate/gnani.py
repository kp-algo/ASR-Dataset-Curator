"""Transcript B: Gnani Prisma v3.0. Detects the language itself, so it is also a second language opinion."""

from pathlib import Path

import httpx

from .cache import Api, AuthError, sha256_bytes
from .config import Config
from .schema import Transcript

URL = "https://api.vachana.ai/stt/v3"
LANGUAGES = {"bn", "en", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te"}


def parse(raw: dict) -> Transcript:
    if raw.get("success") is not True:
        raise ValueError(f"gnani reported failure: {raw.get('error')}")
    return Transcript(
        text=raw["transcript"].strip(), language=raw.get("detected_language_code"), source="gnani",
        truncated=bool(raw.get("truncated")),
    )


class GnaniClient:
    def __init__(self, api: Api, cfg: Config, key: str, http: httpx.Client):
        self.api, self.cfg, self.key, self.http = api, cfg, key, http

    def transcribe(self, wav: Path) -> Transcript:
        data, model = wav.read_bytes(), self.cfg.models.gnani
        params = {"language_code": "indic-auto", "format": "verbatim"}

        def fn() -> dict:
            if not self.key:
                raise AuthError("GNANI_API_KEY is not set")
            r = self.http.post(
                URL, headers={"X-API-Key-ID": self.key}, data={"model": model, **params},
                files={"audio_file": (wav.name, data, "audio/wav")}, timeout=60)
            r.raise_for_status()
            return r.json()

        return parse(self.api.call(sha256_bytes(data), model, params, fn, validate=parse))
