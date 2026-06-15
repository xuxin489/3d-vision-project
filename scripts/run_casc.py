#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casc.io import load_config, load_episode, write_json
from casc.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Candidate Action Self-Correction.")
    parser.add_argument("--episode", required=True, help="Path to episode JSON.")
    parser.add_argument("--config", default=None, help="Path to YAML config.")
    parser.add_argument("--output", required=True, help="Path to output JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episode = load_episode(args.episode)
    config = load_config(args.config)
    result = run_pipeline(episode, config)
    write_json(args.output, result)
    print(f"Wrote {args.output}")
    print(
        "Summary: "
        f"{result['summary']['num_segments']} segments, "
        f"{result['summary']['num_corrections']} corrections, "
        f"mean confidence {result['summary']['mean_confidence']:.3f}"
    )


if __name__ == "__main__":
    main()
