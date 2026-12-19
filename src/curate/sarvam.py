"""Stage 2: Sarvam batch transcription with speakers and word times, plus re-transcription of single clips."""

import json
import logging
import tempfile
import time
from pathlib import Path

import httpx

from .cache import Api, ApiFailure, AuthError, QuotaExhausted, sha256_bytes
from .config import Config
from .schema import SourceFile, Transcript, Turn, TurnsFile, Word
from .text import normalize

log = logging.getLogger(__name__)
REST_URL = "https://api.sarvam.ai/speech-to-text"


def _words(raw: list[dict] | None) -> list[Word]:
    """Sarvam gives null times for words it could not place. They inherit the previous word's end."""
    out, last = [], 0.0
    for w in raw or []:
        start = last if w["start"] is None else w["start"]
        end = start if w["end"] is None else max(start, w["end"])
        out.append(Word(text=w["text"], start=start, end=end))
        last = end
    return out


def _turns_from_gaps(words: list[Word], gap_s: float) -> list[Turn]:
    groups: list[list[Word]] = []
    for w in words:
        if groups and w.start - groups[-1][-1].end <= gap_s:
            groups[-1].append(w)
        else:
            groups.append([w])
    return [
        Turn(speaker="0", start=g[0].start, end=g[-1].end, text=" ".join(w.text for w in g), words=g)
        for g in groups
    ]


def parse_result(file_id: str, raw: dict, duration: float, diarized: bool, gap_s: float) -> TurnsFile:
    words = _words(raw.get("words"))
    entries = (raw.get("diarized_transcript") or {}).get("entries") or []
    text = (raw.get("transcript") or "").strip()
    if diarized and entries:
        turns = []
        for e in entries:
            start, end = e["start_time_seconds"], e["end_time_seconds"]
            inside = [w for w in words if start <= (w.start + w.end) / 2 < end]
            # Word times are trusted only if they reproduce the speaker's text exactly.
            if normalize(" ".join(w.text for w in inside)) != normalize(e["transcript"]):
                inside = []
            turns.append(Turn(speaker=str(e["speaker_id"]), start=start, end=end, text=e["transcript"], words=inside))
    elif words:
        turns = _turns_from_gaps(words, gap_s)
    elif text:
        turns = [Turn(speaker="0", start=0, end=duration, text=text)]
    else:
        turns = []
    return TurnsFile(
        file_id=file_id, language=raw.get("language_code"), language_prob=raw.get("language_probability"), turns=turns
    )


class SarvamClient:
    def __init__(self, api: Api, cfg: Config, key: str, http: httpx.Client, sdk=None):
        self.api, self.cfg, self.key, self.http, self._sdk = api, cfg, key, http, sdk

    @property
    def sdk(self):
        if self._sdk is None:
            if not self.key:
                raise AuthError("SARVAM_API_KEY is not set")
            from sarvamai import SarvamAI

            self._sdk = SarvamAI(api_subscription_key=self.key)
        return self._sdk

    def _params(self, src: SourceFile) -> dict:
        return {
            "mode": "verbatim", "language_code": "unknown", "timestamp_granularity": "word",
            "with_diarization": src.speaker_source == "diarization",
        }

    def transcribe_files(self, sources: list[SourceFile]) -> dict[str, TurnsFile]:
        """Transcribe recordings, reusing cached ones. Files that fail are logged and left out."""
        model, shas = self.cfg.models.sarvam, {s.file_id: f"{s.sha256}:{s.channel}" for s in sources}
        raw: dict[str, dict] = {}
        for diarized in (True, False):
            group = [s for s in sources if (s.speaker_source == "diarization") == diarized]
            todo = []
            for s in group:
                hit = self.api.get(shas[s.file_id], model, self._params(s))
                if hit is None:
                    todo.append(s)
                else:
                    self.api.stats["cache_hits"] += 1
                    raw[s.file_id] = hit
            size = self.cfg.sarvam.files_per_job
            for i in range(0, len(todo), size):
                batch = todo[i : i + size]
                try:
                    done = self._run_job(batch, self._params(batch[0]))
                except (ApiFailure, QuotaExhausted) as e:
                    if getattr(e, "status", None) in (400, 404):  # the saved job is gone
                        self._pending_path(batch, self._params(batch[0])).unlink(missing_ok=True)
                    log.error("sarvam: %d recordings not transcribed: %s", len(batch), e)
                    continue
                for file_id, response in done.items():
                    src = next(s for s in batch if s.file_id == file_id)
                    try:
                        self._parse(src, response)
                    except (ValueError, KeyError, TypeError, AttributeError) as e:
                        log.error("sarvam: unexpected output for %s, not cached: %r", file_id, e)
                        continue
                    self.api.put(shas[file_id], model, self._params(src), response)
                    raw[file_id] = response
                # Only now is the job safe to forget: its results are on disk.
                self._pending_path(batch, self._params(batch[0])).unlink(missing_ok=True)
        return {s.file_id: self._parse(s, raw[s.file_id]) for s in sources if s.file_id in raw}

    def _parse(self, src: SourceFile, raw: dict) -> TurnsFile:
        diarized = src.speaker_source == "diarization"
        return parse_result(src.file_id, raw, src.duration, diarized, self.cfg.segment.merge_gap_s)

    def _pending_path(self, batch: list[SourceFile], params: dict) -> Path:
        key = json.dumps([[s.file_id for s in batch], self.cfg.models.sarvam, params])
        return self.api.dir / "pending" / f"{sha256_bytes(key.encode())}.txt"

    def _run_job(self, batch: list[SourceFile], params: dict) -> dict[str, dict]:
        """Run one job. Its id is saved first, so an interrupted run resumes it instead of paying again."""
        pending = self._pending_path(batch, params)
        if pending.exists():
            log.info("sarvam: resuming saved job")
            job = self.sdk.speech_to_text_job.get_job(pending.read_text())
        else:
            def submit():
                new = self.sdk.speech_to_text_job.create_job(model=self.cfg.models.sarvam, **params)
                new.upload_files(file_paths=[s.wav_path for s in batch], timeout=600)
                new.start()
                return new

            job = self.api.run(submit)
            pending.parent.mkdir(parents=True, exist_ok=True)
            pending.write_text(job.job_id)
        deadline = time.monotonic() + self.cfg.sarvam.job_timeout_s
        while (state := self.api.run(job.get_status).job_state.lower()) not in ("completed", "failed"):
            if time.monotonic() > deadline:
                raise ApiFailure("sarvam: job still running; rerun later to collect it")
            log.info("sarvam: job is %s", state)
            self.api.sleep(10)
        results = self.api.run(job.get_file_results)
        for f in results["failed"]:
            log.error("sarvam failed on %s: %s", f["file_name"], f["error_message"])
        out = {}
        if results["successful"]:
            with tempfile.TemporaryDirectory() as tmp:
                self.api.run(lambda: job.download_outputs(output_dir=tmp))
                for s in batch:
                    path = Path(tmp) / f"{Path(s.wav_path).name}.json"
                    if path.exists():
                        out[s.file_id] = json.loads(path.read_text(encoding="utf-8"))
        return out

    def transcribe_clip(self, wav: Path) -> Transcript:
        data = wav.read_bytes()
        params = {"mode": "verbatim", "language_code": "unknown"}
        model = self.cfg.models.sarvam

        def fn() -> dict:
            if not self.key:
                raise AuthError("SARVAM_API_KEY is not set")
            r = self.http.post(
                REST_URL, headers={"api-subscription-key": self.key}, data={"model": model, **params},
                files={"file": (wav.name, data, "audio/wav")}, timeout=120)
            r.raise_for_status()
            return r.json()

        def parse(r: dict) -> Transcript:
            return Transcript(text=r["transcript"], language=r.get("language_code"), source="sarvam")

        return parse(self.api.call(sha256_bytes(data), model, {"endpoint": "rest", **params}, fn, validate=parse))
