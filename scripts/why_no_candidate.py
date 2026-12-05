"""Why labelled events get no event candidate: the tracker or the finder rules.

The event model only sees moments the candidate finder picks
(analytics.ball_track.event_candidates); an event with no candidate within ±2
frames can't be found. For each such event this says why, from the cached ball:

- no ball: the tracker found no ball within ±2 frames of the event;
- elsewhere: a ball was found, but over 100 px from the clicked event
  position (bounces and wall rebounds), or outside our court
  (detectors.court_crop): another ball or a false one;
- short pieces: the ball was found near the event, but only in pieces of
  fewer than 3 positions that one ball could travel, which the finder drops;
- no turn: the ball was in a longer piece there, but it neither ended nor
  turned by 30 degrees.

Example (after compare_ball_trackers.py has cached WASB):
    python scripts/why_no_candidate.py --labels evaluation/labels/IMG_1089.json \
        --size wasb wasb-crop
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from compare_ball_trackers import tracked_players  # noqa: E402

from courtvision.analytics.ball_track import (  # noqa: E402
    DEFAULT_MIN_TRACKLET_POINTS,
    event_candidates,
    split_into_tracklets,
)
from courtvision.detectors.court_crop import court_crop  # noqa: E402
from courtvision.detectors.tracknet_adapter import BallPoint  # noqa: E402
from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.labels import load_labels  # noqa: E402

PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
REACH = 2  # frames, as events are scored
ELSEWHERE_PX = 100.0
REASONS = ("no ball", "elsewhere", "short pieces", "no turn")
KINDS = ("impact", "bounce", "wall_rebound")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", nargs="+", required=True, help="Labels files.")
    parser.add_argument(
        "--size", nargs="+", default=["wasb"], help="Ball caches (--tracks-<size>)."
    )
    return parser.parse_args()


def reasons(path: str, size: str) -> tuple[Counter, Counter, dict]:
    """(labelled, covered) per kind, and reason -> per-kind counts."""
    labels = load_labels(path)
    tracks = json.loads(
        (PREDICTIONS_DIR / f"{Path(path).stem}--tracks-{size}.json").read_text()
    )
    labelled, covered = Counter(), Counter()
    why = defaultdict(Counter)
    for segment in (s for s in labels.segments if s.status == "label"):
        cached = tracks["segments"][str(segment.start)]
        points = [
            BallPoint(f, x, y, 0.0 if x is None else 1.0) for f, x, y in cached["ball"]
        ]
        seen = {p.frame: p for p in points if p.visible}
        long_pieces = {
            p.frame
            for t in split_into_tracklets(points)
            if len(t) >= DEFAULT_MIN_TRACKLET_POINTS
            for p in t
        }
        candidates = event_candidates(
            points, tracked_players(segment, cached, labels.fps)
        )
        region = court_crop(
            court_estimate(segment.court_points), (labels.width, labels.height)
        ).polygon.astype(np.float32)
        for event in segment.events:
            if event.kind not in KINDS:
                continue
            labelled[event.kind] += 1
            if any(abs(c - event.frame) <= REACH for c in candidates):
                covered[event.kind] += 1
                continue
            near = [
                seen[f]
                for f in range(event.frame - REACH, event.frame + REACH + 1)
                if f in seen
            ]
            on_court = [
                p for p in near if cv2.pointPolygonTest(region, (p.x, p.y), False) >= 0
            ]
            if event.x is not None:
                on_court = [
                    p
                    for p in on_court
                    if dist((p.x, p.y), (event.x, event.y)) <= ELSEWHERE_PX
                ]
            if not near:
                reason = "no ball"
            elif not on_court:
                reason = "elsewhere"
            elif not any(p.frame in long_pieces for p in on_court):
                reason = "short pieces"
            else:
                reason = "no turn"
            why[reason][event.kind] += 1
    return labelled, covered, why


def main() -> None:
    args = parse_args()
    for size in args.size:
        labelled, covered, why = Counter(), Counter(), defaultdict(Counter)
        for path in args.labels:
            each_labelled, each_covered, each_why = reasons(path, size)
            labelled += each_labelled
            covered += each_covered
            for reason, counts in each_why.items():
                why[reason] += counts
        names = ", ".join(Path(p).stem for p in args.labels)
        print(f"\n{names}, ball from {size}: events with no candidate within ±{REACH}")
        print("| | " + " | ".join(KINDS) + " | all |")
        print("| --- |" + " --- |" * (len(KINDS) + 1))
        rows = [("labelled", labelled), ("with a candidate", covered)]
        rows += [(reason, why[reason]) for reason in REASONS]
        for name, counts in rows:
            cells = [str(counts[kind]) for kind in KINDS]
            print(f"| {name} | " + " | ".join(cells) + f" | {sum(counts.values())} |")


if __name__ == "__main__":
    main()
