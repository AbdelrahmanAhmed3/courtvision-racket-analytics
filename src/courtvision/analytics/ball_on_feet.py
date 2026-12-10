"""Ball points that are really a shoe: they sit on a player's feet and stay there.

A ball tracker can take a bright shoe for the ball. To the hit finders that is a
ball right at a player, so they call a hit nobody made (7 of 8 false hits looked
at on a clip with a player in yellow-green shoes). A real ball crosses a
player's feet in a frame or two; a shoe stays on them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from courtvision.detectors.base import Detection
from courtvision.detectors.tracknet_adapter import BallPoint

FEET_SHARE = 0.18  # the bottom of a player's box taken as the feet
BELOW_SHARE = 0.05  # and this much of the box height under it
SIDE_SHARE = 0.1  # and this much of the box width either side
MIN_SECONDS = 0.13  # on the same player's feet this long is a shoe
MAX_GAP_SECONDS = 0.07  # frames without a ball that do not end the stay


def drop_ball_on_feet(
    ball: Sequence[BallPoint],
    players: Mapping[int, Sequence[tuple[int, Detection]]],
    fps: float,
) -> list[BallPoint]:
    """The ball track with the points that stay on a player's feet marked unseen.

    players: each frame's boxes as (track ID, box).
    """
    min_frames = max(round(MIN_SECONDS * fps), 2)
    max_gap = round(MAX_GAP_SECONDS * fps)
    shoe_frames: set[int] = set()
    stays: dict[int, list[int]] = {}  # track ID -> frames of the stay so far
    for point in ball:
        if point.x is None:
            continue
        on = {
            track_id
            for track_id, box in players.get(point.frame, [])
            if _on_feet(box, point.x, point.y)
        }
        for track_id in list(stays):
            ended = point.frame - stays[track_id][-1] > max_gap + 1
            if track_id not in on or ended:
                frames = stays.pop(track_id)
                if len(frames) >= min_frames:
                    shoe_frames.update(frames)
        for track_id in on:
            stays.setdefault(track_id, []).append(point.frame)
    for frames in stays.values():
        if len(frames) >= min_frames:
            shoe_frames.update(frames)
    return [
        BallPoint(p.frame, None, None, 0.0) if p.frame in shoe_frames else p
        for p in ball
    ]


def _on_feet(box: Detection, x: float, y: float) -> bool:
    width, height = box.x2 - box.x1, box.y2 - box.y1
    return (
        box.x1 - SIDE_SHARE * width <= x <= box.x2 + SIDE_SHARE * width
        and box.y2 - FEET_SHARE * height <= y <= box.y2 + BELOW_SHARE * height
    )
