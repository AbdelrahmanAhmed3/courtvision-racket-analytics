"""Demo: the near players' shot types on a phone clip, as a video and a table (#62).

For each near-team hit (P1 or P2) in a labels file, the hitter's pose around the
hit goes to the shot model (train_shot_classifier.py), which names the stroke and
how sure it is. The hits come from the labels: marked by hand in the label tool,
so the demo shows the shot model on clean hits. Where a hit also has a labelled
stroke, the table says whether the model agrees.

Writes, in outputs/demo/<clip>/:
- overlay.mp4: the near players' skeletons, and for a second after each hit
  "P1 | bandeja | overhead | 62 %";
- shots.md: every hit, and each player's strokes counted.

Needs the clip's pose cache (try_pose.py), which needs a court outline; for a
new clip, make_court_outline.py makes one from the labelled court points.

Example:
    python scripts/demo_shots.py --input ~/Downloads/IMG_1086.MOV \
        --labels evaluation/labels/IMG_1086.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from train_shot_classifier import MODEL_DIR, hitter_poses, track_poses  # noqa: E402
from try_swing_hits import load_pose, near_player_tracks  # noqa: E402

from courtvision.analytics.shot_types import (  # noqa: E402
    BACKHAND_SIDE,
    FOREHAND_SIDE,
    INPUT_NAMES,
    MIN_SCORE,
    ball_side,
    bounce_seconds,
    exact_stroke,
    hit_features,
    hit_inputs,
    pick_group,
    pick_stroke,
)
from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.identity import players_by_track  # noqa: E402
from courtvision.evaluation.labels import (  # noqa: E402
    NEAR_TEAM,
    STROKE_GROUPS,
    load_labels,
)

OUTPUT_DIR = REPO_ROOT / "outputs" / "demo"
GROUP_FRAMES = (-2, -1, 1, 2)  # frames around the hit the group is averaged over
CAPTION_SECONDS = 1.2
OUTPUT_WIDTH = 1280  # the overlay is scaled to this width
# COCO skeleton: pairs of body points to join.
BONES = (
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
)  # fmt: skip
COLOURS = {1: (255, 160, 40), 2: (60, 200, 255)}  # BGR: P1 blue, P2 amber
UNKNOWN = (200, 200, 200)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="The clip.")
    parser.add_argument("--labels", required=True, help="Its labels file.")
    parser.add_argument("--no-video", action="store_true", help="Only the table.")
    parser.add_argument(
        "--draw-ball",
        action="store_true",
        help="Also write overlay-ball.mp4: the tracked ball and its last positions.",
    )
    parser.add_argument(
        "--ball",
        help="Ball track JSON ([frame, x, y] rows), to tell the side of the body "
        "where the racket wrist is hidden.",
    )
    return parser.parse_args()


def load_model(path: str | None = None):
    """The saved stroke model: the one named, else the stroke model of #62. A
    two-step model (train_shot_classifier.py --ball) names the group."""
    import joblib

    return joblib.load(path or MODEL_DIR / "shot_stroke.joblib")


def predict_hits(labels, pose, model, ball=None) -> tuple[list[dict], dict]:
    """Each near hit's predicted stroke, and each frame's near poses by player."""
    hits, skeletons = [], defaultdict(list)
    for segment in labels.segments:
        if segment.status != "label" or segment.rally_start is None:
            continue
        tracks, row_of = near_player_tracks(pose, segment, labels.fps)
        by_track = track_poses(pose, tracks, row_of)
        player_of = players_by_track(segment, tracks)
        for track_id, poses in by_track.items():
            for frame, frame_pose in poses.items():
                skeletons[frame].append((player_of.get(track_id), frame_pose))
        estimate = (
            court_estimate(segment.court_points) if segment.court_points else None
        )
        for event in sorted(segment.events, key=lambda e: e.frame):
            if event.kind != "impact" or event.player not in NEAR_TEAM:
                continue
            poses, _ = hitter_poses(by_track, player_of, event.player, event.frame)
            hit = {"frame": event.frame, "player": event.player, "label": event.stroke}
            if poses is not None:
                hit |= predict_stroke(model, poses, event.frame, labels, estimate, ball)
            hits.append(hit)
    return hits, skeletons


def predict_stroke(model, poses, frame: int, video, estimate, ball, bounces=()) -> dict:
    """The hitter's stroke, how likely the model thinks it is, and what said which
    side of the body it was on (pick_stroke); empty if no pose is near the hit.

    ``video`` has the clip's fps and height; ``ball`` maps frame to the ball's
    (x, y), or is None; ``bounces`` are the frames of the bounces found.
    """
    two_step = len(model["features"]) == len(INPUT_NAMES)
    if two_step:
        features = hit_inputs(poses, frame, video.fps, video.height, estimate, ball)
    else:
        features = hit_features(poses, frame, video.fps, video.height, estimate)
    if features is None:
        return {}
    probabilities = model["model"].predict_proba(features[None, :])[0]
    contact = poses[min(poses, key=lambda f: abs(f - frame))]
    side = ball_side(contact, ball_x(ball, frame))
    if two_step:  # the group by the model, the stroke inside it by the rules
        # Averaged over the frames around the hit: one frame off can flip it.
        around = [
            hit_inputs(poses, frame + o, video.fps, video.height, estimate, ball)
            for o in GROUP_FRAMES
        ]
        around = np.array([row for row in around if row is not None] + [features])
        probabilities = model["model"].predict_proba(around).mean(axis=0)
        group, confidence = pick_group(
            model["model"].classes_,
            probabilities,
            features,
            bounce_seconds(bounces, frame, video.fps),
        )
        stroke, side_from = exact_stroke(group, features, side)
        return {"stroke": stroke, "confidence": confidence, "side_from": side_from}
    stroke, confidence, side_from = pick_stroke(
        model["model"].classes_, probabilities, features, side
    )
    return {"stroke": stroke, "confidence": confidence, "side_from": side_from}


def ball_x(ball: dict | None, frame: int, reach: int = 3) -> float | None:
    """The ball's x in the frame nearest the hit, within reach; None if unseen."""
    near = [f for f in range(frame - reach, frame + reach + 1) if ball and f in ball]
    return ball[min(near, key=lambda f: abs(f - frame))][0] if near else None


def load_ball(path: str | None) -> dict[int, tuple[float, float]] | None:
    """Frame -> the ball's (x, y), where the tracker found it."""
    if path is None:
        return None
    rows = json.loads(Path(path).read_text())
    return {int(f): (float(x), float(y)) for f, x, y in rows if x is not None}


def shown_stroke(hit: dict) -> str:
    """What the demo says, no more than the model is right about.

    Overheads are only "overhead": vibora, bandeja and smash are mixed up (4 of
    7 viboras on IMG_1100 called bandeja). Forehand or backhand is named only
    where the racket wrist was seen at contact, where the side was right on all
    14 of IMG_1100's side strokes; every side mistake there came with the wrist
    hidden, as on a backhand, the arm across the body. Otherwise the group.
    """
    stroke = hit["stroke"]
    group = STROKE_GROUPS[stroke]
    if group == "overhead":
        return "overhead"
    sided = stroke in FOREHAND_SIDE or stroke in BACKHAND_SIDE
    if sided and hit.get("side_from") != "racket":
        return group.replace("_", " ")
    return stroke.replace("_", " ")


def caption(hit: dict) -> str:
    if "stroke" not in hit:
        return f"P{hit['player']} | no pose"
    shown = shown_stroke(hit)
    model = f"{hit['stroke'].replace('_', ' ')} {hit['confidence']:.0%}"
    return f"P{hit['player']} | {shown} | model: {model}"


def write_overlay(path: Path, video: str, labels, hits, skeletons, ball=None) -> None:
    capture = cv2.VideoCapture(str(Path(video).expanduser()))
    scale = min(1.0, OUTPUT_WIDTH / labels.width)
    size = (round(labels.width * scale), round(labels.height * scale))
    h264 = cv2.VideoWriter_fourcc(*"avc1")  # so QuickTime plays it
    writer = cv2.VideoWriter(str(path), h264, labels.fps, size)
    shown = round(CAPTION_SECONDS * labels.fps)
    rallies = [
        (s.rally_start, s.rally_end)
        for s in labels.segments
        if s.status == "label" and s.rally_start is not None
    ]
    for start, end in rallies:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame in range(start, end + 1):
            ok, image = capture.read()
            if not ok:
                break
            for player, pose in skeletons.get(frame, []):
                _draw_skeleton(image, pose, COLOURS.get(player, UNKNOWN))
            if ball is not None:
                _draw_ball(image, ball, frame)
            image = cv2.resize(image, size)
            live = [h for h in hits if 0 <= frame - h["frame"] < shown]
            for row, hit in enumerate(live):
                _draw_caption(image, caption(hit), row, COLOURS[hit["player"]])
            writer.write(image)
    writer.release()
    capture.release()


BALL_TRAIL = 10  # frames of the ball's path drawn behind it


def _draw_ball(image, ball, frame: int) -> None:
    """The ball as a yellow ring with a fading trail; "ball lost" where unseen."""
    radius = max(6, round(image.shape[0] / 90))
    trail = [ball[f] for f in range(frame - BALL_TRAIL, frame) if f in ball]
    for (x1, y1), (x2, y2) in zip(trail, trail[1:], strict=False):
        cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
    if frame in ball:
        x, y = (int(v) for v in ball[frame])
        cv2.circle(image, (x, y), radius, (0, 255, 255), 3, cv2.LINE_AA)
    else:
        height = image.shape[0]
        cv2.putText(
            image,
            "ball lost",
            (image.shape[1] - round(height / 2.6), height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            height / 900,
            (0, 200, 255),
            3,
            cv2.LINE_AA,
        )


def _draw_skeleton(image, pose, colour) -> None:
    thickness = max(2, round(image.shape[0] / 360))
    for a, b in BONES:
        if pose.scores[a] >= MIN_SCORE and pose.scores[b] >= MIN_SCORE:
            start = tuple(int(v) for v in pose.points[a])
            end = tuple(int(v) for v in pose.points[b])
            cv2.line(image, start, end, colour, thickness, cv2.LINE_AA)


def _draw_caption(image, text: str, row: int, colour) -> None:
    font, scale, weight = cv2.FONT_HERSHEY_SIMPLEX, image.shape[1] / 1400, 2
    (width, height), _ = cv2.getTextSize(text, font, scale, weight)
    x, y = 20, 40 + row * int(height * 2.2)
    cv2.rectangle(
        image, (x - 10, y - height - 10), (x + width + 10, y + 12), (0, 0, 0), -1
    )
    cv2.putText(image, text, (x, y), font, scale, colour, weight, cv2.LINE_AA)


def table(labels, hits, model) -> str:
    lines = [f"# Shot types: {labels.video}\n"]
    lines.append(
        f"Model: {model['name']} on the near players' pose (#62). Hits are marked by "
        "hand; the model names each stroke.\n"
    )
    labelled = [h for h in hits if h.get("label") and "stroke" in h]
    if labelled:
        right = sum(h["stroke"] == h["label"] for h in labelled)
        group = sum(
            STROKE_GROUPS[h["stroke"]] == STROKE_GROUPS[h["label"]] for h in labelled
        )
        lines.append(
            f"Against the labelled strokes: {right} of {len(labelled)} strokes and "
            f"{group} of {len(labelled)} groups right (the model may have trained on "
            "this clip).\n"
        )
    for player in NEAR_TEAM:
        counts = Counter(
            h["stroke"] for h in hits if h["player"] == player and "stroke" in h
        )
        if counts:
            listed = ", ".join(
                f"{n} {s.replace('_', ' ')}" for s, n in counts.most_common()
            )
            lines.append(f"- **P{player}:** {listed}")
    lines.append("\n| Time | Player | Stroke | Group | Sure | Labelled |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for hit in hits:
        seconds = hit["frame"] / labels.fps
        time = f"{int(seconds // 60)}:{seconds % 60:04.1f}"
        stroke = hit.get("stroke", "–")
        group = STROKE_GROUPS.get(stroke, "–")
        if hit.get("side_from") == "none":
            stroke += "? (racket and ball hidden)"
        elif hit.get("side_from") == "ball":
            stroke += " (side from the ball)"
        sure = f"{hit['confidence']:.0%}" if "confidence" in hit else "–"
        label = hit.get("label") or ""
        mark = "" if not label or stroke == "–" else (" ✓" if label == stroke else " ✗")
        cells = (time, f"P{hit['player']}", stroke, group, sure, label + mark)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    labels = load_labels(args.labels)
    stem = Path(args.labels).stem
    model = load_model()
    ball = load_ball(args.ball)
    hits, skeletons = predict_hits(labels, load_pose(stem), model, ball)
    out = OUTPUT_DIR / stem
    out.mkdir(parents=True, exist_ok=True)
    (out / "shots.md").write_text(table(labels, hits, model))
    print(f"{len(hits)} near hits -> {out.relative_to(REPO_ROOT)}/shots.md")
    if not args.no_video:
        write_overlay(out / "overlay.mp4", args.input, labels, hits, skeletons)
        if args.draw_ball and ball is not None:
            write_overlay(
                out / "overlay-ball.mp4", args.input, labels, hits, skeletons, ball
            )
            print(f"Ball overlay -> {out.relative_to(REPO_ROOT)}/overlay-ball.mp4")
        print(f"Overlay -> {out.relative_to(REPO_ROOT)}/overlay.mp4")


if __name__ == "__main__":
    main()
