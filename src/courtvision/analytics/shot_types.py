"""The shot type of a near player's hit, from their pose around the hit (#62).

What tells strokes apart, from the author's padel experience: how high the
contact point is, the swing over several frames (a víbora's is faster than a
bandeja's), and where the player stands. So each hit is described by the
hitter's pose from half a second before to a quarter of a second after it,
measured in body heights so a player near the camera counts the same as one
further away:

- at contact: the hitting wrist's height against the head and shoulders, which
  side of the body it is on, and the elbow angle;
- the swing: the hitting wrist's fastest speed, when it comes, and how far the
  wrist rises and moves sideways;
- where the player stands on the court, from the court points.

The hitting wrist is the racket hand's: the right wrist unless the player is
left-handed (every player labelled so far is right-handed). It used to be the
wrist that moves fastest, but in an overhead the free arm often swings hard to
turn the body, so the free arm was measured and a víbora looked like a backhand
volley; ``racket_hand=None`` keeps that rule for comparison. From behind, the
player's right wrist is on the right of the picture, so for a right-hander a
forehand is on the right, and which side of the body the racket wrist is on
narrows the stroke down (pick_stroke). How well each rule does is in
reports/shot_types.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from courtvision.calibration.homography import HomographyEstimate

# COCO body points, as RTMPose gives them.
NOSE, LEFT_SHOULDER, RIGHT_SHOULDER = 0, 5, 6
LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST = 7, 8, 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
MIN_SCORE = 0.5  # a body point counts as found, as in reports/pose.md
BEFORE_SECONDS = 0.5
AFTER_SECONDS = 0.25
CONTACT_REACH = 2  # frames from the hit to look for the contact pose
RACKET_HAND = "right"  # "right", "left", or None for the faster wrist

FEATURE_NAMES = (
    "wrist_over_head",  # hitting wrist height minus nose height, body heights
    "wrist_over_shoulder",
    "wrist_side",  # hitting wrist right of the body's centre line, body heights
    "right_wrist_hits",  # 1 if the hitting wrist is the right one
    "elbow_angle",  # degrees, of the hitting arm
    "other_wrist_over_shoulder",
    "top_speed",  # hitting wrist, body heights per second
    "top_speed_offset",  # seconds from the hit, negative before it
    "wrist_rise",  # hitting wrist height after the window minus before
    "wrist_highest",  # highest hitting wrist in the window, over the shoulder
    "wrist_sweep",  # hitting wrist sideways travel through the window
    "body_height",  # box height as a share of the picture's height
    "court_depth",  # 0.5 at the net, 1 at the near baseline
    "court_across",  # 0 left side line, 1 right
)


@dataclass(frozen=True)
class PoseFrame:
    """One player's pose on one frame."""

    box: np.ndarray  # x1, y1, x2, y2
    points: np.ndarray  # 17 x 2, image pixels
    scores: np.ndarray  # 17


def hit_features(
    poses: Mapping[int, PoseFrame],
    hit_frame: int,
    fps: float,
    image_height: int,
    estimate: HomographyEstimate | None = None,
    racket_hand: str | None = RACKET_HAND,
) -> np.ndarray | None:
    """The hitter's features around a hit, in the order of FEATURE_NAMES.

    ``poses`` maps frame to the hitter's pose. None if no pose is near the hit;
    features that can't be measured are nan. ``racket_hand`` is "right" or
    "left", or None to take the wrist that moves fastest around the hit.
    """
    contact = _nearest_frame(poses, hit_frame, CONTACT_REACH)
    if contact is None:
        return None
    before = round(BEFORE_SECONDS * fps)
    after = round(AFTER_SECONDS * fps)
    window = [f for f in range(hit_frame - before, hit_frame + after + 1) if f in poses]
    wrist, speeds = _hitting_wrist(poses, window, fps, racket_hand)
    pose = poses[contact]
    height = _box_height(pose)
    features = dict.fromkeys(FEATURE_NAMES, np.nan)
    features["body_height"] = height / image_height
    if estimate is not None:
        feet = np.array([[(pose.box[0] + pose.box[2]) / 2, pose.box[3], 1.0]])
        court = estimate.image_to_template @ feet.T
        features["court_across"] = float(court[0, 0] / court[2, 0])
        features["court_depth"] = float(court[1, 0] / court[2, 0])
    if wrist is None:
        return np.array([features[name] for name in FEATURE_NAMES])
    other = LEFT_WRIST if wrist == RIGHT_WRIST else RIGHT_WRIST
    features["right_wrist_hits"] = float(wrist == RIGHT_WRIST)
    features["wrist_over_head"] = _up(pose, wrist, NOSE, height)
    shoulder = RIGHT_SHOULDER if wrist == RIGHT_WRIST else LEFT_SHOULDER
    features["wrist_over_shoulder"] = _up(pose, wrist, shoulder, height)
    other_shoulder = LEFT_SHOULDER if wrist == RIGHT_WRIST else RIGHT_SHOULDER
    features["other_wrist_over_shoulder"] = _up(pose, other, other_shoulder, height)
    centre = _centre_line(pose)
    if pose.scores[wrist] >= MIN_SCORE and centre is not None:
        features["wrist_side"] = float((pose.points[wrist][0] - centre) / height)
    elbow = RIGHT_ELBOW if wrist == RIGHT_WRIST else LEFT_ELBOW
    features["elbow_angle"] = _angle(pose, shoulder, elbow, wrist)
    if speeds:
        top = max(speeds, key=speeds.get)
        features["top_speed"] = speeds[top]
        features["top_speed_offset"] = (top - hit_frame) / fps
    heights = {
        f: _up(poses[f], wrist, shoulder, _box_height(poses[f]))
        for f in window
        if poses[f].scores[wrist] >= MIN_SCORE
    }
    heights = {f: h for f, h in heights.items() if not np.isnan(h)}
    if len(heights) >= 2:
        first, last = min(heights), max(heights)
        features["wrist_rise"] = heights[last] - heights[first]
        features["wrist_highest"] = max(heights.values())
        sideways = [
            poses[f].points[wrist][0] / _box_height(poses[f]) for f in (first, last)
        ]
        features["wrist_sweep"] = float(sideways[1] - sideways[0])
    return np.array([features[name] for name in FEATURE_NAMES])


def _nearest_frame(poses: Mapping[int, PoseFrame], frame: int, reach: int):
    near = [f for f in range(frame - reach, frame + reach + 1) if f in poses]
    return min(near, key=lambda f: abs(f - frame)) if near else None


def _box_height(pose: PoseFrame) -> float:
    return float(max(pose.box[3] - pose.box[1], 1.0))


def _up(pose: PoseFrame, point: int, reference: int, height: float) -> float:
    """How far ``point`` is above ``reference``, in body heights; nan if unseen."""
    if pose.scores[point] < MIN_SCORE or pose.scores[reference] < MIN_SCORE:
        return np.nan
    return float((pose.points[reference][1] - pose.points[point][1]) / height)


def _angle(pose: PoseFrame, a: int, b: int, c: int) -> float:
    if min(pose.scores[a], pose.scores[b], pose.scores[c]) < MIN_SCORE:
        return np.nan
    first = pose.points[a] - pose.points[b]
    second = pose.points[c] - pose.points[b]
    norms = np.linalg.norm(first) * np.linalg.norm(second)
    if norms == 0:
        return np.nan
    cosine = np.clip(np.dot(first, second) / norms, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _hitting_wrist(poses, window: list[int], fps: float, racket_hand: str | None):
    """The racket hand's wrist, or the one that moves fastest in the window if
    the hand is None, and its speed per frame."""
    if racket_hand not in ("right", "left", None):
        raise ValueError(f"racket_hand must be right, left or None: {racket_hand}")
    wrists = {"right": (RIGHT_WRIST,), "left": (LEFT_WRIST,)}.get(
        racket_hand, (LEFT_WRIST, RIGHT_WRIST)
    )
    best, best_speeds, best_top = None, {}, -1.0
    for wrist in wrists:
        speeds = {}
        for frame in window:
            last = poses.get(frame - 1)
            pose = poses[frame]
            if last is None or min(pose.scores[wrist], last.scores[wrist]) < MIN_SCORE:
                continue
            move = np.linalg.norm(pose.points[wrist] - last.points[wrist])
            speeds[frame] = float(move / _box_height(pose) * fps)
        top = max(speeds.values(), default=-1.0)
        if top > best_top:
            best, best_speeds, best_top = wrist, speeds, top
    return best, best_speeds


# Strokes hit on the racket hand's side of the body, and on the other side.
FOREHAND_SIDE = {"forehand", "forehand_volley", "vibora", "bandeja", "smash"}
FOREHAND_SIDE |= {"bajada", "rulo"}
BACKHAND_SIDE = {"backhand", "backhand_volley"}


def _centre_line(pose: PoseFrame) -> float | None:
    """The body's centre line in the picture, from the hips, or both shoulders if
    the hips are hidden (often near the picture's bottom edge); None if neither."""
    hips = [p for p in (LEFT_HIP, RIGHT_HIP) if pose.scores[p] >= MIN_SCORE]
    shoulders = [
        p for p in (LEFT_SHOULDER, RIGHT_SHOULDER) if pose.scores[p] >= MIN_SCORE
    ]
    body = hips or (shoulders if len(shoulders) == 2 else [])
    return float(np.mean([pose.points[p][0] for p in body])) if body else None


def body_centre_x(pose: PoseFrame) -> float:
    """The body's centre line in the picture, or the box's centre if unseen."""
    centre = _centre_line(pose)
    return float((pose.box[0] + pose.box[2]) / 2) if centre is None else centre


def ball_side(pose: PoseFrame, ball_x: float | None) -> float:
    """How far right of the body the ball is, in body heights; nan if unseen."""
    if ball_x is None:
        return np.nan
    return float((ball_x - body_centre_x(pose)) / _box_height(pose))


def pick_stroke(
    classes, probabilities, features: np.ndarray, ball: float = np.nan
) -> tuple[str, float, str]:
    """The model's most likely stroke on the side of the body the racket is on,
    how likely the model thinks it is, and what said which side.

    The side is the racket wrist's side of the body where it is seen, which is
    right more often than the model (reports/shot_types.md). Where it is hidden,
    the ball's side at contact (``ball``, from ball_side). Strokes on the other
    side are ruled out (a lob or serve, on neither side, stays possible). With
    neither, the model decides alone.
    """
    side = features[FEATURE_NAMES.index("wrist_side")]
    source = "racket"
    if np.isnan(side):
        side, source = ball, "ball"
    allowed = np.ones(len(classes), bool)
    if np.isnan(side):
        source = "none"
    else:
        ruled_out = BACKHAND_SIDE if side > 0 else FOREHAND_SIDE
        allowed = np.array([c not in ruled_out for c in classes])
    best = int(np.argmax(np.where(allowed, probabilities, -1.0)))
    return str(classes[best]), float(probabilities[best]), source
