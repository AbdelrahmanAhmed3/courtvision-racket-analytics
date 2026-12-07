"""Trial: near players' hits where the ball and the swing agree (#62 demo).

Neither way of finding hits works alone on the phone clips: the ball model misses
hits where the ball is lost and calls passes near a player hits, and wrist-speed
peaks find a third of the hits with four false peaks for each true one
(reports/pose.md). A hit kept only where both agree should be rarer but more
often right. For each labelled rally this finds:

- ball hits: the shipped event model's impacts (analytics.ball_events), or every
  ball candidate (a turn or gap in the ball's path near a player);
- swing peaks: a near player's fastest wrist, at or above a threshold;
- agreed hits: a ball hit with a near player's peak within --reach frames. The
  hit is at the ball's frame, and the hitter is the player who swung;

and scores them against the labelled near-team impacts (P1 and P2) within ±2
frames: how many hits are found, how many found hits are real, and whether the
named hitter is right.

Needs the pose cache (try_pose.py) and the players and ball caches
(compare_ball_trackers.py).

Example:
    python scripts/try_agreed_hits.py --labels evaluation/labels/IMG_1086.json \
        evaluation/labels/IMG_1089.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from try_swing_hits import (  # noqa: E402
    PEAK_GAP_SECONDS,
    PREDICTIONS_DIR,
    load_pose,
    near_player_tracks,
    peaks,
    tracked_players,
    wrist_speeds,
)

from courtvision.analytics.ball_events import detect_ball_events  # noqa: E402
from courtvision.analytics.ball_track import event_candidates  # noqa: E402
from courtvision.detectors.tracknet_adapter import BallPoint  # noqa: E402
from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.identity import players_by_track  # noqa: E402
from courtvision.evaluation.labels import NEAR_TEAM, load_labels  # noqa: E402

TOLERANCE = 2  # frames, as the event scores
THRESHOLDS = (1.0, 1.5, 2.0, 3.0)  # body heights per second
SOURCES = ("model", "candidates", "model, same player")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", nargs="+", required=True, help="Labels files.")
    parser.add_argument(
        "--reach", type=int, default=3, help="Frames between ball hit and swing peak."
    )
    return parser.parse_args()


def agreed_hits(ball_frames, swing_peaks, reach: int) -> list[tuple[int, int]]:
    """(frame, track ID) for each ball hit with a swing peak within reach.

    The nearest peak names the hitter; a ball hit with none is dropped, and so is
    a second ball hit claiming the same peak.
    """
    hits, used = [], set()
    for frame in sorted(ball_frames):
        near = [
            (abs(peak - frame), peak, track_id)
            for peak, track_id in swing_peaks
            if abs(peak - frame) <= reach and (peak, track_id) not in used
        ]
        if near:
            _, peak, track_id = min(near)
            used.add((peak, track_id))
            hits.append((frame, track_id))
    return hits


def same_hitter_hits(
    impacts, players, swing_peaks, tracks, reach: int, swing_time: bool = False
) -> list[tuple[int, int]]:
    """Like agreed_hits, but the player the ball model names as nearest the ball
    must be the one who swung: their box centres at most a box width apart.

    impacts: (frame, track ID of the nearest player, from the four-ID tracker);
    tracks: the near players' pose boxes by frame, as (track ID, box). With
    swing_time, a hit is at the swing peak's frame, not the ball's.
    """
    hits, used = [], set()
    for frame, nearest in sorted(impacts):
        hitter = next((b for t, b in players.get(frame, []) if t == nearest), None)
        if hitter is None:
            continue
        near = [
            (abs(peak - frame), peak, track_id)
            for peak, track_id in swing_peaks
            if abs(peak - frame) <= reach
            and (peak, track_id) not in used
            and _same_box(hitter, _box_at(tracks, track_id, frame))
        ]
        if near:
            _, peak, track_id = min(near)
            used.add((peak, track_id))
            hits.append((peak if swing_time else frame, track_id))
    return hits


def _box_at(tracks, track_id: int, frame: int):
    for offset in (0, -1, 1, -2, 2):
        for t, box in tracks.get(frame + offset, []):
            if t == track_id:
                return box
    return None


def _same_box(first, second) -> bool:
    if second is None:
        return False
    dx = (first.x1 + first.x2 - second.x1 - second.x2) / 2
    dy = (first.y1 + first.y2 - second.y1 - second.y2) / 2
    return (dx * dx + dy * dy) ** 0.5 <= max(first.x2 - first.x1, 1.0)


def score(found, labelled) -> dict[str, int]:
    """found: (frame, player or None); labelled: (frame, player) near hits."""
    matched, right = set(), 0
    true_found = 0
    for frame, player in found:
        match = next(
            (
                (f, p)
                for f, p in labelled
                if abs(f - frame) <= TOLERANCE and (f, p) not in matched
            ),
            None,
        )
        if match is not None:
            matched.add(match)
            true_found += 1
            right += player == match[1]
    return {
        "labelled": len(labelled),
        "found": len(found),
        "true": true_found,
        "hitter_right": right,
    }


def rally_results(path: str, reach: int) -> dict:
    labels = load_labels(path)
    stem = Path(path).stem
    pose = load_pose(stem)
    cache = json.loads((PREDICTIONS_DIR / f"{stem}--tracks-wasb.json").read_text())
    gap = round(PEAK_GAP_SECONDS * labels.fps)
    totals = defaultdict(lambda: defaultdict(int))
    for segment in labels.segments:
        if segment.status != "label" or segment.rally_start is None:
            continue
        cached = cache["segments"][str(segment.start)]
        ball = [
            BallPoint(f, x, y, 0.0 if x is None else 1.0) for f, x, y in cached["ball"]
        ]
        players = tracked_players(segment, cached, labels.fps)
        in_rally = range(
            segment.rally_start - TOLERANCE, segment.rally_end + TOLERANCE + 1
        )
        impacts = [
            (e.frame, e.track_id)
            for e in detect_ball_events(
                ball,
                players,
                court_estimate(segment.court_points),
                labels.fps,
                labels.height,
            )
            if e.kind == "impact" and e.frame in in_rally
        ]
        ball_frames = {
            "model": [frame for frame, _ in impacts],
            "candidates": [f for f in event_candidates(ball, players) if f in in_rally],
        }
        labelled = [
            (e.frame, e.player)
            for e in segment.events
            if e.kind == "impact" and e.player in NEAR_TEAM
        ]
        tracks, row_of = near_player_tracks(pose, segment, labels.fps)
        speeds = wrist_speeds(pose, tracks, row_of, labels.fps)
        player_of = players_by_track(segment, tracks)
        for threshold in THRESHOLDS:
            swing = [
                (frame, track_id)
                for track_id, speed in speeds.items()
                for frame in peaks(speed, threshold, gap)
                if frame in in_rally
            ]
            for source in SOURCES:
                pairs = (
                    same_hitter_hits(impacts, players, swing, tracks, reach)
                    if source == "model, same player"
                    else agreed_hits(ball_frames[source], swing, reach)
                )
                found = [(frame, player_of.get(track_id)) for frame, track_id in pairs]
                for key, value in score(found, labelled).items():
                    totals[(source, threshold)][key] += value
        for source in ("model", "candidates"):  # the ball alone, for comparison
            alone = [(frame, None) for frame in ball_frames[source]]
            for key, value in score(alone, labelled).items():
                totals[(source, None)][key] += value
    return totals


def main() -> None:
    args = parse_args()
    totals = defaultdict(lambda: defaultdict(int))
    for path in args.labels:
        for key, values in rally_results(path, args.reach).items():
            for name, value in values.items():
                totals[key][name] += value
    print(f"Near-team hits, ±{TOLERANCE} frames, swing within ±{args.reach} frames")
    print(
        "| Ball hits | Swing peak at least | Found | Real | Hits found | Hitter right |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    for (source, threshold), t in sorted(
        totals.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        swing = "ball alone" if threshold is None else f"{threshold:g} body h/s"
        real = f"{t['true']} ({t['true'] / max(t['found'], 1):.0%})"
        recall = f"{t['true']} of {t['labelled']} ({t['true'] / t['labelled']:.0%})"
        hitter = "–" if threshold is None else f"{t['hitter_right']} of {t['true']}"
        print(f"| {source} | {swing} | {t['found']} | {real} | {recall} | {hitter} |")


if __name__ == "__main__":
    main()
