"""Make a clip's court outline for try_pose.py from its labelled court points.

The outline is the court floor's edge projected into the picture with the court
points of the first segment that has them, clipped to the picture, and the row
where the net meets the floor. It is used instead of one traced by eye.

Example:
    python scripts/make_court_outline.py --labels evaluation/labels/IMG_1100.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.labels import load_labels  # noqa: E402

OUTLINE_DIR = REPO_ROOT / "configs" / "court_outlines"


def outline(labels) -> dict:
    segment = next(s for s in labels.segments if s.court_points)
    to_image = court_estimate(segment.court_points).template_to_image

    def project(u: float, v: float):
        point = to_image @ np.array([u, v, 1.0])
        return None if point[2] <= 0 else (point[0] / point[2], point[1] / point[2])

    steps = np.linspace(0, 1, 41)
    edge = [(t, 0.0) for t in steps] + [(1.0, t) for t in steps]
    edge += [(t, 1.0) for t in steps[::-1]] + [(0.0, t) for t in steps[::-1]]
    points = [
        (min(max(x, 0), labels.width), min(max(y, 0), labels.height))
        for p in map(lambda uv: project(*uv), edge)
        if p is not None
        for x, y in [p]
    ]
    hull = cv2.convexHull(np.float32(points)).reshape(-1, 2)
    net = [p for p in (project(0.0, 0.5), project(1.0, 0.5)) if p is not None]
    return {
        "clip": labels.video,
        "note": "Court floor projected from the court points marked in the labels "
        "file (first segment with a court), clipped to the picture; not traced by "
        "eye. net_base_y is the image row where the net meets the floor: people "
        "whose feet are above it are on the far side.",
        "image_width": labels.width,
        "image_height": labels.height,
        "net_base_y": round(float(np.mean([y for _, y in net]))),
        "polygon": [[round(float(x)), round(float(y))] for x, y in hull],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", required=True, help="Labels file with a court.")
    args = parser.parse_args()
    labels = load_labels(args.labels)
    path = OUTLINE_DIR / f"phone_{Path(args.labels).stem}.json"
    path.write_text(json.dumps(outline(labels), indent=2) + "\n")
    print(f"Wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
