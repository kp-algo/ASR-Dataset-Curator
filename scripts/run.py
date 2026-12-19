"""Run the curation pipeline. Safe to rerun: API responses are cached."""

import argparse
import logging
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

from curate.cache import AuthError
from curate.config import load_config
from curate.pipeline import STAGES, make_clients, run_pipeline


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--zip", type=Path, help="sample archive (default: paths.zip in the config)")
    p.add_argument("--stage", type=int, choices=range(1, len(STAGES) + 1), help="run only this stage")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv()
    cfg = load_config(args.config)
    if args.zip:
        cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"zip": args.zip})})
    if args.stage in (None, 1):
        if missing := [x for x in ("ffmpeg", "ffprobe") if not shutil.which(x)]:
            print(f"Missing {', '.join(missing)}. Install with: sudo apt install ffmpeg", file=sys.stderr)
            return 1
        if not cfg.paths.zip.exists():
            print(f"Sample archive not found: {cfg.paths.zip}", file=sys.stderr)
            return 1
    try:
        run_pipeline(cfg, make_clients(cfg), args.stage)
    except AuthError as e:
        print(f"Stopped, API key problem: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"Missing input, run the earlier stages first: {e.filename}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
