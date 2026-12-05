"""The ball on every frame of the labelled rallies, for training and scoring
the ball tracker (#77, #79).

Kept apart from the clip's labels file (labels.py), in <clip>--ball.json next
to it, because it is written by its own tool (scripts/label_ball.py) and both
tools save their whole file after every change.

Each frame of a rally is one of:

- ``seen``: the ball's centre, in image pixels;
- ``hidden``: the ball is in the picture but can't be seen, behind a player,
  the racket or the net post;
- ``out``: the ball is outside the picture, above its top edge for a lob or
  beyond its sides.

Hidden and out are kept apart so a tracker learns "nothing to see" only where
there really is nothing in the picture, not at its edges.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from courtvision.evaluation.labels import VideoLabels

SCHEMA_VERSION = 1
SEEN, HIDDEN, OUT = "seen", "hidden", "out"
STATES = (SEEN, HIDDEN, OUT)


@dataclass(frozen=True)
class BallMark:
    frame: int
    state: str
    x: float | None = None
    y: float | None = None

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"Unknown ball state: {self.state}")
        if (self.state == SEEN) != (self.x is not None and self.y is not None):
            raise ValueError("A seen ball has a position, and only a seen ball")


@dataclass
class BallLabels:
    video: str
    # Rally (the labels file's segment start) -> frame -> mark.
    rallies: dict[int, dict[int, BallMark]] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def mark(self, rally: int, mark: BallMark) -> None:
        self.rallies.setdefault(rally, {})[mark.frame] = mark

    def get(self, rally: int, frame: int) -> BallMark | None:
        return self.rallies.get(rally, {}).get(frame)


def ball_labels_path(labels_path: str | Path) -> Path:
    """evaluation/labels/IMG_1089.json -> evaluation/labels/IMG_1089--ball.json"""
    path = Path(labels_path)
    return path.with_name(f"{path.stem}--ball.json")


def is_ball_labels_path(path: str | Path) -> bool:
    return Path(path).stem.endswith("--ball")


def save_ball_labels(ball: BallLabels, path: str | Path) -> None:
    """One line per rally: [frame, x, y] seen, [frame, "hidden"] or [frame, "out"]."""
    rallies = {}
    for rally, marks in sorted(ball.rallies.items()):
        rallies[str(rally)] = [
            [m.frame, round(m.x, 1), round(m.y, 1)]
            if m.state == SEEN
            else [m.frame, m.state]
            for m in sorted(marks.values(), key=lambda m: m.frame)
        ]
    lines = [
        "{",
        f' "schema_version": {ball.schema_version},',
        f' "video": {json.dumps(ball.video)},',
        ' "rallies": {',
    ]
    items = [f"  {json.dumps(r)}: {json.dumps(m)}" for r, m in rallies.items()]
    lines += [",\n".join(items), " }", "}"] if items else [" }", "}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, path)


def load_ball_labels(path: str | Path) -> BallLabels:
    data = json.loads(Path(path).read_text())
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported ball labels schema: {data.get('schema_version')}"
        )
    unknown = set(data) - {"schema_version", "video", "rallies"}
    if unknown:
        raise ValueError(f"Unknown fields in ball labels file: {sorted(unknown)}")
    ball = BallLabels(data["video"])
    for rally, marks in data["rallies"].items():
        for item in marks:
            if len(item) == 3:
                mark = BallMark(int(item[0]), SEEN, float(item[1]), float(item[2]))
            else:
                mark = BallMark(int(item[0]), item[1])
            ball.mark(int(rally), mark)
    return ball


def rally_frames(labels: VideoLabels) -> dict[int, range]:
    """The frames to label: each labelled rally, from its start to its end."""
    return {
        s.start: range(s.rally_start, s.rally_end + 1)
        for s in labels.segments
        if s.status == "label" and s.rally_start is not None and s.rally_end is not None
    }


def find_ball_problems(ball: BallLabels, labels: VideoLabels) -> list[str]:
    """What is wrong with a ball labels file, given its clip's labels."""
    problems = []
    if ball.video != labels.video:
        problems.append(f"Ball labels are for {ball.video}, not {labels.video}")
    rallies = rally_frames(labels)
    for rally, marks in ball.rallies.items():
        if rally not in rallies:
            problems.append(f"Rally at {rally}: not a labelled rally")
            continue
        for frame, mark in sorted(marks.items()):
            if frame not in rallies[rally]:
                problems.append(f"Rally at {rally}: frame {frame} is outside the rally")
            elif mark.state == SEEN and not (
                0 <= mark.x < labels.width and 0 <= mark.y < labels.height
            ):
                problems.append(f"Frame {frame}: the ball is outside the picture")
    return problems


def progress(ball: BallLabels, labels: VideoLabels) -> tuple[int, int]:
    """(frames labelled, frames to label) over the labelled rallies."""
    rallies = rally_frames(labels)
    done = sum(
        frame in frames
        for rally, frames in rallies.items()
        for frame in ball.rallies.get(rally, {})
    )
    return done, sum(len(frames) for frames in rallies.values())
