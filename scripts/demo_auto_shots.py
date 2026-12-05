"""Demo: shot types on an unlabelled phone clip, with hits found automatically (#62).

demo_shots.py takes the hits from a labels file. A new clip has none, so here a
hit is where the ball and the swing agree (try_agreed_hits.py): an impact from
the shipped ball-event model with a wrist-speed peak within 3 frames, by the
same near player the ball model names as nearest the ball. On the labelled phone
clips (1086, 1089) this finds about a quarter of the near hits, and 71 % of what
it finds is real, so the video shows the shot model on the hits it can find, not
on every hit.

The hitter is the player whose wrist peaked; P1 is the near player on the left,
P2 on the right, at the hit.

Needs, for the clip and the same --start / --end:
- the pose cache (try_pose.py), which also caches the people on court;
- court points for the event model: a labels file of a clip filmed from the same
  phone spot (--court-from).

Writes, in outputs/demo/<clip>/ (<name> is --name, default overlay):
- <name>.mp4: the --show frames, with a numbered caption after each hit;
- <name>-check.mp4: each hit alone, from 1 s before to 0.7 s after, at half
  speed, to check by eye whether it is a hit and whether the stroke is right;
- <name>.md: the hits, with the same numbers and two columns to fill in.
The ball track is cached in outputs/predictions/.

Example:
    python scripts/demo_auto_shots.py --input ~/Downloads/IMG_1100.MOV \
        --court-outline configs/court_outlines/phone_IMG_1100.json \
        --court-from evaluation/labels/IMG_1099.json --start 0 --end 4801 \
        --show 0-1200 3000-4801 --name rest
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from compare_ball_trackers import read_frames  # noqa: E402
from demo_shots import (  # noqa: E402
    CAPTION_SECONDS,
    COLOURS,
    OUTPUT_DIR,
    OUTPUT_WIDTH,
    _draw_caption,
    _draw_skeleton,
    caption,
    load_model,
    predict_stroke,
)
from train_shot_classifier import track_poses  # noqa: E402
from try_agreed_hits import same_hitter_hits  # noqa: E402
from try_pose import DEFAULT_SIZE, find_players  # noqa: E402
from try_swing_hits import (  # noqa: E402
    PEAK_GAP_SECONDS,
    PREDICTIONS_DIR,
    load_pose,
    near_player_tracks,
    peaks,
    wrist_speeds,
)

from courtvision.analytics.ball_events import detect_ball_events  # noqa: E402
from courtvision.detectors.base import Detection  # noqa: E402
from courtvision.detectors.tracknet_adapter import BallPoint, get_device  # noqa: E402
from courtvision.detectors.wasb_adapter import (  # noqa: E402
    DEFAULT_WASB_WEIGHTS,
    ensure_wasb_weights,
    infer_ball_track_frames,
    load_wasb_model,
)
from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.identity import replay_tracker  # noqa: E402
from courtvision.evaluation.labels import (  # noqa: E402
    NEAR_TEAM,
    STROKE_GROUPS,
    load_labels,
)
from courtvision.tracking.fixed_count_tracker import FixedCountTracker  # noqa: E402

SWING_THRESHOLD = 1.5  # body heights per second; 71 % of found hits real on 1086+1089
REACH = 3  # frames between the ball's impact and the swing peak
CHECK_BEFORE, CHECK_AFTER = 1.0, 0.7  # seconds of each check clip around the hit
CHECK_SLOWER = 2  # check clips play at half speed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="The clip.")
    parser.add_argument("--court-outline", required=True, help="As for try_pose.py.")
    parser.add_argument(
        "--court-from", required=True, help="Labels file with the same camera's court."
    )
    parser.add_argument("--start", type=int, required=True, help="First frame.")
    parser.add_argument("--end", type=int, required=True, help="Frame to stop before.")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu.")
    parser.add_argument(
        "--show",
        nargs="+",
        type=_frame_range,
        metavar="START-END",
        help="Frame ranges for the video and table (default: --start to --end).",
    )
    parser.add_argument(
        "--name", default="overlay", help="Output name: <name>.mp4, .md, -check.mp4."
    )
    return parser.parse_args()


def _frame_range(text: str) -> tuple[int, int]:
    start, end = text.split("-")
    return int(start), int(end)


def ball_track(args, stem: str) -> list[BallPoint]:
    """WASB's ball on every frame of the range, cached."""
    cache = PREDICTIONS_DIR / f"{stem}--ball-wasb-{args.start}-{args.end}.json"
    if not cache.exists():
        device = get_device(args.device)
        model = load_wasb_model(ensure_wasb_weights(DEFAULT_WASB_WEIGHTS), device)
        capture = cv2.VideoCapture(str(Path(args.input).expanduser()))
        frames = tqdm(
            read_frames(capture, args.start, args.end),
            total=args.end - args.start,
            desc="ball",
        )
        points = infer_ball_track_frames(frames, args.start, model, device)
        capture.release()
        cache.write_text(json.dumps([[p.frame, p.x, p.y] for p in points]) + "\n")
    return [
        BallPoint(f, x, y, 0.0 if x is None else 1.0)
        for f, x, y in json.loads(cache.read_text())
    ]


def tracked_players(args, fps: float) -> dict:
    """Everyone on court (try_pose's people cache) with the four-ID tracker."""
    found = find_players(
        SimpleNamespace(
            input=args.input,
            court_outline=args.court_outline,
            start=args.start,
            end=args.end,
            size=DEFAULT_SIZE,
            device=args.device,
        )
    )
    boxes = defaultdict(list)
    for frame, people in found.items():
        for x1, y1, x2, y2, confidence in people:
            boxes[frame].append(
                Detection(frame, "person", confidence, x1, y1, x2, y2, "")
            )
    return replay_tracker(FixedCountTracker, boxes, range(args.start, args.end), fps)


def side_player(by_track, track_id: int, frame: int, width: int) -> int | None:
    """P1 if the hitter is the left of the two near players at the hit, else P2."""
    at = {
        t: poses[min(poses, key=lambda f: abs(f - frame))]
        for t, poses in by_track.items()
        if poses and min(abs(f - frame) for f in poses) <= 2
    }
    if track_id not in at:
        return None
    centre = lambda pose: float(np.mean(pose.box[[0, 2]]))  # noqa: E731
    others = [centre(p) for t, p in at.items() if t != track_id]
    if not others:
        return 1 if centre(at[track_id]) < width / 2 else 2  # alone: by half
    return 1 if centre(at[track_id]) < min(others) else 2


def main() -> None:
    args = parse_args()
    stem = Path(args.input).stem
    capture = cv2.VideoCapture(str(Path(args.input).expanduser()))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()

    court_points = next(
        s.court_points for s in load_labels(args.court_from).segments if s.court_points
    )
    estimate = court_estimate(court_points)
    ball = ball_track(args, stem)
    players = tracked_players(args, fps)
    impacts = [
        (e.frame, e.track_id)
        for e in detect_ball_events(ball, players, estimate, fps, height)
        if e.kind == "impact"
    ]

    pose = load_pose(stem)
    span = SimpleNamespace(start=args.start, end=args.end)
    tracks, row_of = near_player_tracks(pose, span, fps)
    by_track = track_poses(pose, tracks, row_of)
    speeds = wrist_speeds(pose, tracks, row_of, fps)
    gap = round(PEAK_GAP_SECONDS * fps)
    swings = [
        (frame, track_id)
        for track_id, speed in speeds.items()
        for frame in peaks(speed, SWING_THRESHOLD, gap)
    ]
    found = same_hitter_hits(impacts, players, swings, tracks, REACH)

    model = load_model()
    video = SimpleNamespace(fps=fps, height=height)
    ball_at = {p.frame: (p.x, p.y) for p in ball if p.x is not None}
    hits = []
    for frame, track_id in found:
        player = side_player(by_track, track_id, frame, width)
        hit = {"frame": frame, "player": player or 0, "label": None}
        hit |= predict_stroke(
            model, by_track[track_id], frame, video, estimate, ball_at
        )
        hits.append(hit)

    ranges = args.show or [(args.start, args.end)]
    shown = [h for h in hits if any(a <= h["frame"] < b for a, b in ranges)]
    for number, hit in enumerate(shown, start=1):
        hit["number"] = number
    out = OUTPUT_DIR / stem
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "ball_impacts": len(impacts),
        "swing_peaks": len(swings),
        "hits": len(hits),
    }
    (out / f"{args.name}.md").write_text(
        table(stem, ranges, fps, shown, summary, model)
    )
    skeletons = defaultdict(list)
    for poses in by_track.values():
        for frame, frame_pose in poses.items():
            skeletons[frame].append(frame_pose)
    video = (args.input, fps, (width, height))
    write_video(
        out / f"{args.name}.mp4",
        video,
        [(a, b, 1, None) for a, b in ranges],
        shown,
        skeletons,
    )
    before, after = round(CHECK_BEFORE * fps), round(CHECK_AFTER * fps)
    write_video(
        out / f"{args.name}-check.mp4",
        video,
        [(h["frame"] - before, h["frame"] + after, CHECK_SLOWER, h) for h in shown],
        shown,
        skeletons,
    )
    print(
        f"{summary['ball_impacts']} ball impacts, {summary['swing_peaks']} swing "
        f"peaks, {len(hits)} agreed hits, {len(shown)} shown -> "
        f"{out.relative_to(REPO_ROOT)}/{args.name}*"
    )


def write_video(path, video, pieces, hits, skeletons) -> None:
    """The frames of each piece (start, end, times each frame is written, hit).

    A piece with a hit is a check clip: only that hit's caption, numbered, held
    for the whole piece. Otherwise each hit's caption shows for CAPTION_SECONDS.
    """
    source, fps, size = video
    scale = min(1.0, OUTPUT_WIDTH / size[0])
    out_size = (round(size[0] * scale), round(size[1] * scale))
    capture = cv2.VideoCapture(str(Path(source).expanduser()))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, out_size)
    shown = round(CAPTION_SECONDS * fps)
    for start, end, repeat, focus in pieces:
        start = max(start, 0)
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame in range(start, end):
            ok, image = capture.read()
            if not ok:
                break
            for frame_pose in skeletons.get(frame, []):
                _draw_skeleton(image, frame_pose, (255, 255, 255))
            image = cv2.resize(image, out_size)
            if focus is None:
                live = [h for h in hits if 0 <= frame - h["frame"] < shown]
                texts = [(f"{h['number']}. {caption(h)}", h) for h in live]
            else:
                when = "HIT" if abs(frame - focus["frame"]) <= 1 else ""
                texts = [
                    (f"Hit {focus['number']} of {len(hits)}  {when}", focus),
                    (caption(focus), focus),
                ]
            for row, (text, hit) in enumerate(texts):
                _draw_caption(
                    image, text, row, COLOURS.get(hit["player"], (200, 200, 200))
                )
            seconds = frame / fps
            cv2.putText(
                image,
                f"{int(seconds // 60)}:{seconds % 60:04.1f}",
                (20, out_size[1] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                out_size[0] / 1400,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            for _ in range(repeat):
                writer.write(image)
    writer.release()
    capture.release()


def table(stem, ranges, fps, hits, summary, model) -> str:
    shown = ", ".join(f"{_time(a / fps)}–{_time(b / fps)}" for a, b in ranges)
    lines = [f"# Shot types: {stem}, {shown}, no labels\n"]
    lines.append(
        f"Model: {model['name']} on the near players' pose (#62). Hits found "
        f"automatically over the whole clip: {summary['ball_impacts']} ball impacts "
        f"and {summary['swing_peaks']} swing peaks, {summary['hits']} where they "
        f"agree, {len(hits)} of them in this video. On labelled phone clips this "
        "finds about 1 hit in 4, and 71 % of what it finds is real.\n"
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
    lines.append(
        "\n| # | Time | Player | Stroke | Group | Sure | Real hit? | Stroke right? |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for hit in hits:
        stroke = hit.get("stroke", "–")
        cells = (
            str(hit["number"]),
            _time(hit["frame"] / fps),
            f"P{hit['player']}" if hit["player"] else "?",
            stroke,
            STROKE_GROUPS.get(stroke, "–"),
            f"{hit['confidence']:.0%}" if "confidence" in hit else "–",
            "",
            "",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


if __name__ == "__main__":
    main()
