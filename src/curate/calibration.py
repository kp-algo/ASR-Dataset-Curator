"""Choose the CER threshold from hand-labelled clips."""

from collections import defaultdict


def pick_threshold(
    cers: list[float], good: list[bool], min_precision: float, weights: list[float] | None = None
) -> tuple[float, float, float]:
    """Highest threshold whose accepted clips reach `min_precision`. Returns (threshold, precision, recall)."""
    weights = weights or [1.0] * len(cers)
    total_good = sum(w for g, w in zip(good, weights) if g)
    best = None
    for t in sorted(set(cers)):
        picked = [(g, w) for c, g, w in zip(cers, good, weights) if c <= t]
        good_w = sum(w for g, w in picked if g)
        precision = good_w / sum(w for _, w in picked)
        if good_w and precision >= min_precision:
            best = (t, precision, good_w / total_good)
    if best is None:
        raise ValueError(f"no threshold reaches precision {min_precision}")
    return best


def band_of(cer: float, edges: tuple[float, ...] = (0.10, 0.20, 0.40)) -> int:
    return sum(cer > e for e in edges)


def stratified(items: list[tuple[str, float, str]], n: int) -> list[str]:
    """Pick n ids from (id, cer, language), spreading evenly over CER band and language."""
    groups: dict[tuple[int, str], list[str]] = defaultdict(list)
    for clip_id, cer, lang in items:
        groups[band_of(cer), lang].append(clip_id)
    queues, out = [groups[k] for k in sorted(groups)], []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out
