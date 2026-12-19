"""Stage 5: quality signals for each clip. Pure functions, no network."""

import math
from collections import Counter, defaultdict
from statistics import median

from .audio import AudioStats
from .config import Config, SignalsCfg
from .schema import Clip, Signals, Transcript
from .text import cer, dominant_script, expected_scripts, jaccard, lang_base, normalize, same_language

ALL = "*"


def has_repetition(text: str, cfg: SignalsCfg) -> bool:
    words, n = normalize(text).split(), cfg.repeat_ngram
    counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return max(counts.values(), default=0) >= cfg.repeat_count


def chars_per_sec(clip: Clip) -> float:
    return len(normalize(clip.text_a)) / max(clip.core_end - clip.core_start, 0.01)


def cps_bounds(clips: list[Clip], cfg: Config) -> dict[str, tuple[float, float]]:
    """Normal speaking-rate range per language. Languages with few clips share the pooled range."""
    s, rates = cfg.signals, defaultdict(list)
    for c in clips:
        if normalize(c.text_a):
            rates[lang_base(c.language_sarvam) or ALL].append(chars_per_sec(c))
    if not rates:
        return {}

    def bounds(values: list[float]) -> tuple[float, float]:
        mid = median(values)
        spread = max(median(abs(v - mid) for v in values), s.mad_floor_ratio * mid)
        return mid - s.mad_k * spread, mid + s.mad_k * spread

    pooled = bounds([v for vs in rates.values() for v in vs])
    out = {k: bounds(v) if len(v) >= s.mad_min_clips else pooled for k, v in rates.items()}
    return out | {ALL: pooled}


def _script_fits(text: str, languages: tuple[str | None, ...], min_share: float) -> bool:
    """False when almost no words use the language's script, which means a translation or romanized text.

    A majority test would reject code-mixed speech, where English words often dominate.
    """
    allowed = set().union(*(expected_scripts(lang) for lang in languages))
    scripts = [x for w in normalize(text).split() if (x := dominant_script(w))]
    return not allowed or not scripts or sum(x in allowed for x in scripts) / len(scripts) >= min_share


def compute_signals(
    clip: Clip, b: Transcript | None, stats: AudioStats, bounds: dict[str, tuple[float, float]], cfg: Config
) -> Signals:
    s, a_text, b_text = cfg.signals, clip.text_a, b.text if b else ""
    has_a, has_b = bool(normalize(a_text)), bool(normalize(b_text))
    agreement = cer(a_text, b_text) if b else None
    b_lang = b.language if b else None
    lid = same_language(clip.language_sarvam, b_lang) if lang_base(clip.language_sarvam) and lang_base(b_lang) else None
    langs = (clip.language_sarvam, b_lang)
    a_fits = _script_fits(a_text, langs, s.script_min_share)
    b_fits = _script_fits(b_text, langs, s.script_min_share)
    a_loops, b_loops = has_repetition(a_text, s), has_repetition(b_text, s)
    loops_agree = a_loops and agreement is not None and agreement <= cfg.decide.cer_accept
    silent_text = stats.speech_ratio < s.speech_ratio_min and (has_a or has_b)
    rate = chars_per_sec(clip)
    lo, hi = bounds.get(lang_base(clip.language_sarvam) or ALL, bounds.get(ALL, (-math.inf, math.inf)))
    voiced = stats.speech_ratio * clip.duration
    coverage = min(1.0, sum(w.end - w.start for w in clip.words) / voiced) if clip.words and voiced else None

    hard = {
        "both_empty": not has_a and not has_b,
        "repetition": a_loops and not loops_agree,
        "text_on_silence": silent_text,
        "script_mismatch": has_a and has_b and not a_fits and not b_fits,
        "too_short": clip.core_end - clip.core_start < cfg.segment.min_clip_s - 1e-6,
        "heavy_overlap": clip.overlap_ratio > cfg.segment.heavy_overlap_ratio,
        "low_snr": stats.snr_db < s.snr_reject_db,
    }
    soft = {
        "lid_disagree": lid is False,
        "script_a_mismatch": has_a and not a_fits and b_fits,
        "repetition_agreed": loops_agree,
        "b_repetition": b_loops and not a_loops,
        "chars_per_sec": has_a and not lo <= rate <= hi,
        "low_coverage": coverage is not None and coverage < s.coverage_min,
        "noisy": s.snr_reject_db <= stats.snr_db < s.snr_soft_db,
        "clipping": stats.clipping_ratio > s.clipping_soft,
        "overlap": clip.overlap_flag and clip.overlap_ratio <= cfg.segment.heavy_overlap_ratio,
        "b_truncated": bool(b and b.truncated),
    }
    out = Signals(
        clip_id=clip.clip_id, cer_agreement=agreement, jaccard=jaccard(a_text, b_text) if b else None,
        lid_agree=lid, script_ok=a_fits, whisper_conf=None, repetition=a_loops, chars_per_sec=rate,
        coverage=coverage, text_on_silence=silent_text, snr_db=stats.snr_db, clipping_ratio=stats.clipping_ratio,
        speech_ratio=stats.speech_ratio,
        soft_flags=[k for k, v in soft.items() if v], hard_flags=[k for k, v in hard.items() if v],
    )
    return with_whisper(out, clip, b, cfg) if b and b.source == "whisper" else out


def with_whisper(s: Signals, clip: Clip, c: Transcript, cfg: Config) -> Signals:
    """Add what Whisper reveals about the clip."""
    hard = list(s.hard_flags)
    if c.no_speech_prob is not None and c.no_speech_prob > cfg.decide.no_speech_max and normalize(clip.text_a):
        hard.append("no_speech")
    conf = math.exp(c.avg_logprob) if c.avg_logprob is not None else None
    return s.model_copy(update={"whisper_conf": conf, "hard_flags": hard})
