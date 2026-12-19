"""Stage 6: accept, vote, judge, reject or send to review. Network calls are passed in as functions."""

import hashlib
import math
from collections.abc import Callable
from typing import Literal

from .cache import ApiFailure, QuotaExhausted
from .config import Config
from .schema import Clip, Decision, JudgeResult, Signals, Transcript
from .signals import has_repetition, with_whisper
from .text import cer, normalize, same_language

GetC = Callable[[], Transcript]
GetJudge = Callable[[dict[str, str], list[str]], JudgeResult]


def band(s: Signals, cfg: Config) -> Literal["reject", "accept", "judge"]:
    if s.hard_flags:
        return "reject"
    agree = s.cer_agreement is not None and s.cer_agreement <= cfg.decide.cer_accept
    return "accept" if agree and not s.soft_flags and s.lid_agree is not False else "judge"


def majority_language(labels: list[str | None]) -> str | None:
    """The first label that a second source confirms."""
    for i, x in enumerate(labels):
        if any(same_language(x, y) for j, y in enumerate(labels) if j != i):
            return x
    return None


def _agree(x: str, y: str, limit: float) -> bool:
    score = cer(x, y) if normalize(x) and normalize(y) else None
    return score is not None and score <= limit


def vote(a: str, b: Transcript | None, c: Transcript, cfg: Config) -> str | None:
    """The winning pair must include C: A and B alone already failed to settle this clip."""
    if has_repetition(c.text, cfg.signals) or (c.compression_ratio or 0) > cfg.signals.compression_ratio_max:
        return None
    if _agree(a, c.text, cfg.decide.cer_accept):
        return a
    if b and _agree(b.text, c.text, cfg.decide.cer_accept):
        return b.text
    return None


def judged_text(v: JudgeResult, candidates: dict[str, str]) -> str:
    return v.transcript.strip() if v.verdict == "corrected" else candidates.get(v.verdict, "")


def apply_verdict(
    v: JudgeResult, candidates: dict[str, str], language: str | None, s: Signals, cfg: Config
) -> Decision:
    text, problems = judged_text(v, candidates), []
    if v.verdict != "unusable":
        if v.confidence < cfg.decide.judge_conf:
            problems.append("judge_low_confidence")
        if "multiple_speakers" in v.issues:
            problems.append("multiple_speakers")
        if "overlap" in s.soft_flags and v.model in cfg.decide.overlap_blind_judges:
            problems.append("overlap_not_checked")
        if not normalize(text):
            problems.append("judge_empty_transcript")
        elif v.verdict == "corrected" and not any(
            _agree(c, text, cfg.decide.corrected_cer) for c in candidates.values()
        ):
            problems.append("judge_rewrote_transcript")
    accepted = v.verdict != "unusable" and not problems
    return Decision(
        clip_id=s.clip_id, signals=s, language=language or v.language,
        status="accepted" if accepted else "rejected" if v.verdict == "unusable" else "needs_review",
        transcript=text if accepted else "", transcript_source="judge" if accepted else None,
        reject_reasons=["judge_unusable"] if v.verdict == "unusable" else problems,
        judge_verdict=v.verdict, judge_confidence=v.confidence, transcript_judge=v.transcript,
        judge_review_required=True, judge_result=v,
    )


def decide(clip: Clip, b: Transcript | None, s: Signals, get_c: GetC, get_judge: GetJudge, cfg: Config) -> Decision:
    labels = [clip.language_sarvam, b.language if b else None]

    def result(signals: Signals, whisper: Transcript | None = None, **kw) -> Decision:
        kw.setdefault("language", majority_language(labels) or clip.language_sarvam)
        return Decision(clip_id=clip.clip_id, signals=signals, whisper=whisper, **kw)

    where = band(s, cfg)
    if where == "reject":
        # Flags listed in the config may hide usable speech, so a person should check those clips.
        allowed = set(cfg.decide.human_check_flags)
        if s.cer_agreement is not None and s.cer_agreement <= cfg.decide.cer_accept:
            allowed |= set(cfg.decide.human_check_flags_if_agree)
        recoverable = set(s.hard_flags) <= allowed
        return result(s, status="needs_review" if recoverable else "rejected", reject_reasons=s.hard_flags)
    if where == "accept":
        return result(s, status="accepted", transcript=clip.text_a, transcript_source="agreement")

    c = None
    b_is_whisper = b is not None and b.source == "whisper"
    if not b_is_whisper and len(s.soft_flags) <= cfg.decide.max_soft_flags_for_vote:
        try:
            c = get_c()
        except (QuotaExhausted, ApiFailure):
            pass
    if c:
        s = with_whisper(s, clip, c, cfg)
        labels.append(c.language)
        if s.hard_flags:
            return result(s, c, status="rejected", reject_reasons=s.hard_flags)
        winner, language = vote(clip.text_a, b, c, cfg), majority_language(labels)
        if winner and language:
            return result(s, c, status="accepted", transcript=winner, transcript_source="vote", language=language)
    if (
        s.cer_agreement is not None and s.cer_agreement > cfg.decide.cer_reject
        and s.whisper_conf is not None and s.whisper_conf < cfg.decide.low_conf
    ):
        return result(s, c, status="needs_review", reject_reasons=["low_agreement_low_confidence"])

    candidates = {"A": clip.text_a} | ({"B": b.text} if b else {}) | ({"C": c.text} if c else {})
    try:
        v = get_judge(candidates, sorted({x for x in labels if x}))
    except (QuotaExhausted, ApiFailure):
        return result(s, c, status="needs_review", reject_reasons=["judge_unavailable"],
                      judge_review_required=True)
    d = apply_verdict(v, candidates, majority_language(labels), s, cfg)
    return d.model_copy(update={"whisper": c})


def audit_sample(accepted_ids: list[str], cfg: Config) -> list[str]:
    """A fixed pseudo-random share of the accepted clips, independent of their order."""
    ranked = sorted(accepted_ids, key=lambda i: hashlib.sha256(f"{cfg.seed}:{i}".encode()).digest())
    return ranked[: math.ceil(len(ranked) * cfg.decide.audit_fraction)]


def apply_audit(d: Decision, v: JudgeResult, candidates: dict[str, str], cfg: Config) -> Decision:
    """Record whether the judge confirms an accepted clip. A disputed clip goes to review."""
    agrees = v.verdict != "unusable" and _agree(d.transcript, judged_text(v, candidates), cfg.decide.cer_accept)
    update: dict = {
        "audited": True, "audit_agrees": agrees, "judge_verdict": v.verdict,
        "judge_confidence": v.confidence, "transcript_judge": v.transcript,
        "judge_result": v,
    }
    if not agrees:
        update |= {"status": "needs_review", "reject_reasons": ["audit_disagreement"],
                   "transcript": "", "transcript_source": None}
    return d.model_copy(update=update)
