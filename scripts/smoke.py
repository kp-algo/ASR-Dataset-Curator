"""Send one short clip (under 30 s) to all four services and report what comes back.

Run this before the first full run.
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from curate.config import load_config
from curate.pipeline import make_clients
from curate.prep import prepare_file


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv()
    cfg = load_config("config.yaml")
    clients, failed = make_clients(cfg), []
    with tempfile.TemporaryDirectory() as tmp:
        work = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"interim": Path(tmp)})})
        sources = prepare_file(args.audio, work)
        if not sources or sources[0].duration > 30:
            print("Need a readable audio file of 30 seconds or less.", file=sys.stderr)
            return 1
        src = sources[0]
        wav, found = Path(src.wav_path), {}

        def attempt(name, fn):
            try:
                found[name] = fn()
                print(f"\n== {name}\n{found[name]}")
            except Exception as e:  # report every service, even when one is down
                failed.append(name)
                print(f"\n== {name} FAILED: {type(e).__name__}: {e}")

        attempt("sarvam", lambda: clients.sarvam.transcribe_files([src])[src.file_id])
        attempt("gnani", lambda: clients.gnani.transcribe(wav))
        attempt("whisper", lambda: clients.whisper.transcribe(wav))
        text = {k: found[v].text for k, v in (("B", "gnani"), ("C", "whisper")) if v in found}
        attempt("gemini", lambda: clients.judge.judge(wav, {"A": ""} | text, []))

    if turns := (found["sarvam"].turns if "sarvam" in found else None):
        spans = sorted((t.start, t.end) for t in turns)
        print("\n== Checks")
        print("Word times usable on", sum(bool(t.words) for t in turns), "of", len(turns), "turns")
        print("Diarized turns overlap:", any(b[0] < a[1] for a, b in zip(spans, spans[1:])))
        print("Digits in Sarvam text (want False):", any(c.isdigit() for t in turns for c in t.text))
    if "gnani" in found:
        print("Digits in Gnani text (want False):", any(c.isdigit() for c in found["gnani"].text))
    print("\nFailed:", ", ".join(failed) or "none")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
