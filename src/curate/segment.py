"""Stage 3: turn diarized turns into single-speaker clips of trainable length."""

import re
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import Config, SegmentCfg
from .schema import Clip, SourceFile, Turn, Word

EPS = 1e-6
_SENTENCE_END = re.compile(r"[.?!।॥]$")


def _clean(turns: list[Turn], duration: float) -> list[Turn]:
    out = []
    for t in turns:
        start, end = max(0.0, t.start), min(duration, t.end)
        if end > start:
            out.append(t.model_copy(update={"start": start, "end": end}))
    return sorted(out, key=lambda t: (t.start, t.end))


def _trim_small_overlaps(turns: list[Turn], limit: float) -> tuple[list[Turn], list[Turn]]:
    """Cut short overlaps at turn edges, removing the overlapped words along with their audio.

    Returns the turns and the cut regions, which padding must not add back. Without word timings
    the text cannot be trimmed to match, so the overlap stays and the clip is flagged.
    """
    out, cuts = [t.model_copy() for t in turns], []
    for i, a in enumerate(out):
        for b in out[i + 1 :]:
            if b.start >= a.end:
                break
            if b.speaker == a.speaker or b.end <= a.end or a.end - b.start >= limit:
                continue
            before = [w for w in a.words if w.end <= b.start + EPS]
            after = [w for w in b.words if w.start >= a.end - EPS]
            if not before or not after:
                continue
            a.words, a.end, a.text = before, before[-1].end, " ".join(w.text for w in before)
            b.words, b.start, b.text = after, after[0].start, " ".join(w.text for w in after)
            cuts.append(Turn(speaker="", start=a.end, end=b.start, text=""))
    return sorted(out, key=lambda t: (t.start, t.end)), cuts


def _merge(turns: list[Turn], cfg: SegmentCfg) -> list[Turn]:
    out: list[Turn] = []
    for t in turns:
        last = out[-1] if out else None
        if (
            last
            and last.speaker == t.speaker
            and t.start - last.end < cfg.merge_gap_s
            and max(last.end, t.end) - last.start <= cfg.max_clip_s
        ):
            out[-1] = Turn(
                speaker=t.speaker, start=last.start, end=max(last.end, t.end),
                text=f"{last.text} {t.text}".strip(),
                words=last.words + t.words if last.words and t.words else [],
            )
        else:
            out.append(t)
    return out


def _split_at_words(t: Turn, cfg: SegmentCfg) -> list[Turn]:
    pieces, words, start = [], t.words, t.start

    def piece(ws: list[Word], end: float) -> Turn:
        return Turn(speaker=t.speaker, start=start, end=end, text=" ".join(w.text for w in ws), words=ws)

    while t.end - start > cfg.max_clip_s:
        limit = start + cfg.max_clip_s
        fits = [i for i in range(len(words) - 1) if words[i].end <= limit + EPS]
        if words[-1].end <= limit + EPS:  # only trailing silence is over the limit
            return [*pieces, piece(words, limit)]
        good = [
            i for i in fits
            if words[i].end >= start + cfg.max_clip_s / 2 and t.end - words[i + 1].start >= cfg.min_clip_s
        ]
        sentences = [i for i in good if _SENTENCE_END.search(words[i].text)]
        if sentences:
            cut = sentences[-1]
        elif good:
            cut = max(good, key=lambda i: (round(words[i + 1].start - words[i].end, 3), i))
        elif len(words) > 1:
            cut = fits[-1] if fits else 0
        else:
            return [*pieces, piece(words, limit)]
        pieces.append(piece(words[: cut + 1], min(words[cut].end, limit)))
        words = words[cut + 1 :]
        start = words[0].start
    return [*pieces, piece(words, t.end)]


def _split_at_quiet(t: Turn, energy: np.ndarray, frame_s: float, cfg: SegmentCfg) -> list[Turn]:
    cuts, start = [t.start], t.start
    while t.end - start > cfg.max_clip_s:
        lo = int((start + cfg.max_clip_s / 2) / frame_s)
        hi = int(min(start + cfg.max_clip_s, t.end - cfg.min_clip_s) / frame_s)
        window = energy[lo:hi]
        start = (lo + int(np.argmin(window))) * frame_s if len(window) else start + cfg.max_clip_s
        cuts.append(start)
    cuts.append(t.end)
    return [Turn(speaker=t.speaker, start=a, end=b, text="") for a, b in zip(cuts, cuts[1:])]


def _overlap(a: Turn, others: list[Turn]) -> float:
    """Seconds of `a` during which at least one other speaker is talking."""
    spans = sorted((max(a.start, o.start), min(a.end, o.end)) for o in others if o.start < a.end and o.end > a.start)
    total, reach = 0.0, a.start
    for lo, hi in spans:
        total += max(0.0, hi - max(lo, reach))
        reach = max(reach, hi)
    return total


def _pad(core: Turn, neighbours: list[Turn], duration: float, pad: float) -> tuple[float, float]:
    left, right = max(0.0, core.start - pad), min(duration, core.end + pad)
    for n in neighbours:
        if n.end <= core.start + EPS:
            left = max(left, n.end)
        elif n.start < core.start:
            left = core.start
        if n.start >= core.end - EPS:
            right = min(right, n.start)
        elif n.end > core.end:
            right = core.end
    return min(left, core.start), max(right, core.end)


def segment_turns(
    turns: list[Turn], file_id: str, energy: np.ndarray, duration: float, cfg: Config
) -> tuple[list[Clip], list[Clip]]:
    """Return (kept, dropped). `energy` is the per-frame level of the whole file."""
    c, frame_s = cfg.segment, cfg.audio.frame_ms / 1000
    trimmed, cuts = _trim_small_overlaps(_clean(turns, duration), c.overlap_trim_s)
    pieces: list[tuple[Turn, bool]] = []
    for t in _merge(trimmed, c):
        if t.end - t.start <= c.max_clip_s:
            pieces.append((t, False))
        elif t.words:
            pieces += [(p, False) for p in _split_at_words(t, c)]
        else:
            pieces += [(p, True) for p in _split_at_quiet(t, energy, frame_s, c)]
    kept, dropped, used = [], [], set()
    for p, redo in pieces:
        speaker = f"{file_id}_spk{re.sub(r'[^A-Za-z0-9]+', '-', p.speaker)}"
        base = clip_id = f"{speaker}_{round(p.start * 1000)}"
        n = 2
        while clip_id in used:
            clip_id, n = f"{base}-{n}", n + 1
        used.add(clip_id)
        others = [t for t in trimmed if t.speaker != p.speaker]
        overlap = _overlap(p, others)
        start, end = _pad(p, others + cuts + [q for q, _ in pieces if q is not p], duration, c.pad_s)
        clip = Clip(
            clip_id=clip_id, file_id=file_id, speaker_id=speaker, start=start, end=end,
            core_start=p.start, core_end=p.end, text_a=p.text, words=p.words,
            overlap_ratio=overlap / (p.end - p.start), overlap_flag=overlap > EPS, needs_retranscribe=redo,
        )
        (kept if p.end - p.start >= c.min_clip_s - EPS else dropped).append(clip)
    return kept, dropped


def cut_clips(clips: list[Clip], src: SourceFile, out_dir: Path) -> None:
    """Write each clip's audio and set its wav_path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(src.wav_path) as f:
        for c in clips:
            f.seek(round(c.start * f.samplerate))
            x = f.read(round(c.duration * f.samplerate), dtype="int16")
            path = out_dir / f"{c.clip_id}.wav"
            sf.write(path, x, f.samplerate, subtype="PCM_16")
            c.wav_path = str(path)
