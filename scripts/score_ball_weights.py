"""Score WASB weights frame by frame on clips with the ball labelled (#79).

Every labelled rally of each clip is scored, so use clips the weights were not
trained on. Each set of weights sees our court only, as finetune_wasb.py
trains and tests it; scores are the same: right (within 10 px), wrong place,
missed, and a ball made up on hidden and out frames.

Example:
    python scripts/score_ball_weights.py \
        --clip evaluation/labels/IMG_1099.json ~/Downloads/IMG_1099.MOV \
        --weights outputs/models/wasb_padel_all.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finetune_wasb import line, load_rallies, predict, score  # noqa: E402

from courtvision.detectors.tracknet_adapter import get_device  # noqa: E402
from courtvision.detectors.wasb_adapter import (  # noqa: E402
    DEFAULT_WASB_WEIGHTS,
    ensure_wasb_weights,
    load_wasb_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--clip",
        nargs=2,
        action="append",
        required=True,
        metavar=("LABELS", "VIDEO"),
        help="A clip's labels JSON and video; repeat for more clips.",
    )
    parser.add_argument(
        "--weights", nargs="+", required=True, help="Fine-tuned weights to score."
    )
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    device = get_device(args.device)
    models = {
        "tennis (WASB)": load_wasb_model(
            ensure_wasb_weights(DEFAULT_WASB_WEIGHTS), device
        )
    }
    for path in args.weights:
        models[Path(path).stem] = load_wasb_model(path, device)
    clips = []
    for labels, video in args.clip:
        rallies, pixels = load_rallies(argparse.Namespace(labels=labels, video=video))
        clips.append((Path(labels).stem, rallies, pixels))

    print("| Clip | Weights | Right | Wrong place | Missed | Ball made up | F1 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name, rallies, pixels in clips:
        for label, model in models.items():
            found = {r.start: predict(torch, model, device, pixels, r) for r in rallies}
            print(f"| {name} " + line(label, score(rallies, found)), flush=True)


if __name__ == "__main__":
    main()
