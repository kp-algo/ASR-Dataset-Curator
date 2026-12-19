"""Choose the CER accept threshold from clips labelled by ear.

1. calibrate.py --export labels.csv   write about 50 clips to label
2. Listen to each clip and fill `label` with good or bad. Good means the transcript is word-for-word right.
3. calibrate.py labels.csv            print the threshold, precision and recall
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from curate.calibration import band_of, pick_threshold, stratified
from curate.config import load_config
from curate.schema import Clip, Signals, read_jsonl, write_text_atomic

FIELDS = ["clip_id", "audio", "language", "transcript", "label"]  # CER is left out so it cannot bias the labeller


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", type=Path)
    p.add_argument("--export", action="store_true", help="create the file to label")
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--precision", type=float, default=0.95)
    args = p.parse_args()
    cfg = load_config("config.yaml")
    clips = {c.clip_id: c for c in read_jsonl(cfg.paths.interim / "clips.jsonl", Clip)}
    # The threshold only ever decides clips with no flags, so only those are sampled.
    cers = {
        s.clip_id: s.cer_agreement for s in read_jsonl(cfg.paths.interim / "signals.jsonl", Signals)
        if s.cer_agreement is not None and not s.hard_flags and not s.soft_flags
    }
    if args.export:
        if args.labels.exists():
            print(f"{args.labels} exists and may hold your labels. Move it first.", file=sys.stderr)
            return 1
        chosen = stratified([(i, c, clips[i].language_sarvam or "unknown") for i, c in sorted(cers.items())], args.n)
        with open(args.labels, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows([i, clips[i].wav_path, clips[i].language_sarvam, clips[i].text_a, ""] for i in chosen)
        print(f"Wrote {len(chosen)} clips to {args.labels}")
        return 0

    with open(args.labels, encoding="utf-8-sig", newline="") as f:
        rows = [(r["clip_id"], r["label"].strip().lower()) for r in csv.DictReader(f)]
    bad = [i for i, label in rows if label not in ("good", "bad", "")]
    if bad:
        print(f"Labels must be good or bad. Check: {', '.join(bad)}", file=sys.stderr)
        return 1
    labelled = [(i, label == "good") for i, label in rows if label and i in cers]
    stale = sum(bool(label) and i not in cers for i, label in rows)
    if stale:
        print(f"Ignored {stale} labels whose clips are no longer eligible.", file=sys.stderr)
    population = Counter(band_of(c) for c in cers.values())
    sampled = Counter(band_of(cers[i]) for i, _ in labelled)
    weights = [population[band_of(cers[i])] / sampled[band_of(cers[i])] for i, _ in labelled]
    try:
        t, precision, recall = pick_threshold(
            [cers[i] for i, _ in labelled], [g for _, g in labelled], args.precision, weights)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    write_text_atomic(cfg.paths.interim / "calibration.json", json.dumps(
        {"labels": len(labelled), "threshold": t, "precision": precision, "recall": recall}))
    print(f"{len(labelled)} labels: threshold {t:.3f}, precision {precision:.2f}, recall {recall:.2f}")
    print("Set decide.cer_accept in config.yaml, then rerun scripts/run.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
