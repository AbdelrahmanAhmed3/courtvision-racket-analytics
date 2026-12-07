"""Hits where the ball is hidden at contact: it vanishes near a player and
comes back going another way, while that player swings.

From a phone behind the near players, the ball is often hidden by the hitter's
own body at contact, so the ball events see the turn late or not at all. Here
the ball's last position before it vanished names the player (nearest to it),
and a wrist-speed peak of that player's while the ball is hidden confirms the
hit. The hit is put in the middle of the hidden frames: on IMG_1100's labelled
hits a wrist peak is anywhere from 5 frames before contact to 6 after, and the
middle of the gap was within 2 frames of the labelled contact more often (10 of
19 hidden-ball hits, against 7 at the peak).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from courtvision.detectors.base import Detection
from courtvision.detectors.tracknet_adapter import BallPoint

MAX_HIDDEN_SECONDS = 0.5
MIN_TURN_DEGREES = 20.0  # 20, 30 and 45 tried on IMG_1100: 20 found most
DIRECTION_FRAMES = 3  # seen frames before and after the gap that give the path
REACH_FRAMES = 3  # a swing peak may fall this far outside the hidden frames


def hidden_ball_hits(
    ball: Sequence[BallPoint],
    tracks: Mapping[int, Sequence[tuple[int, Detection]]],
    swing_peaks: Sequence[tuple[int, int]],
    fps: float,
    max_hidden_seconds: float = MAX_HIDDEN_SECONDS,
    min_turn_degrees: float = MIN_TURN_DEGREES,
) -> list[tuple[int, int]]:
    """(middle frame of the hidden ball, track ID) for each hidden-ball hit.

    ball: one point per frame, x None where the ball was not found; tracks: the
    near players' boxes by frame, as (track ID, box); swing_peaks: (frame,
    track ID) of each wrist-speed peak. The player must be at most a box height
    from the ball where it vanished.
    """
    seen = {p.frame: (p.x, p.y) for p in ball if p.x is not None}
    frames = sorted(seen)
    index = {frame: i for i, frame in enumerate(frames)}
    max_hidden = max_hidden_seconds * fps
    hits = []
    for gone, back in zip(frames, frames[1:], strict=False):
        hidden = back - gone - 1
        if not 1 <= hidden <= max_hidden:
            continue
        before = frames[max(index[gone] - DIRECTION_FRAMES, 0)]
        after = frames[min(index[back] + DIRECTION_FRAMES, len(frames) - 1)]
        if before == gone or after == back:
            continue
        turn = _turn_degrees(seen[before], seen[gone], seen[back], seen[after])
        if turn < min_turn_degrees:
            continue
        player = _nearest_player(tracks.get(gone, []), seen[gone])
        if player is None:
            continue
        swung = any(
            track_id == player and gone - REACH_FRAMES <= frame <= back + REACH_FRAMES
            for frame, track_id in swing_peaks
        )
        if swung:
            hits.append(((gone + back) // 2, player))
    return hits


def _turn_degrees(before, gone, back, after) -> float:
    """The angle between the path into the gap and the path out of it."""
    incoming = (gone[0] - before[0], gone[1] - before[1])
    outgoing = (after[0] - back[0], after[1] - back[1])
    lengths = math.hypot(*incoming) * math.hypot(*outgoing)
    if lengths == 0:
        return 0.0
    cosine = (incoming[0] * outgoing[0] + incoming[1] * outgoing[1]) / lengths
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _nearest_player(players: Sequence[tuple[int, Detection]], point) -> int | None:
    """The track ID of the box nearest the point, if within a box height."""
    best, best_distance = None, math.inf
    for track_id, box in players:
        dx = max(box.x1 - point[0], 0.0, point[0] - box.x2)
        dy = max(box.y1 - point[1], 0.0, point[1] - box.y2)
        distance = math.hypot(dx, dy)
        if distance <= box.y2 - box.y1 and distance < best_distance:
            best, best_distance = track_id, distance
    return best
