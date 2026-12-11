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


# What the ball does around a hit (#117). Several strokes are told apart by the
# ball, not the body: a lob climbs after the hit, a serve has no ball followed
# before it. Speeds are in picture heights per second, positive down the image.
BALL_FEATURE_NAMES = (
    "ball_out_dy",  # vertical speed after the hit (negative: up the picture)
    "ball_out_speed",
    "ball_rise",  # how far up the picture the ball climbs within RISE_SECONDS
    "ball_in_dy",  # vertical speed before the hit
    "ball_in_speed",
    "ball_followed",  # seconds the ball was followed up to the hit, to a maximum
    "ball_over_head",  # the ball above the nose at contact, body heights
    "ball_far_seconds",  # seconds of the last FAR_SECONDS the ball was past the net
)
INPUT_NAMES = FEATURE_NAMES + BALL_FEATURE_NAMES
BALL_REACH_SECONDS = 0.4  # how far from the hit the ball's path is looked for
BALL_PATH_POINTS = 5  # seen positions a direction is measured over
RISE_SECONDS = 0.6
FOLLOWED_GAP_SECONDS = 0.5  # the ball unseen this long was not being followed
FOLLOWED_MAX_SECONDS = 5.0
FAR_SECONDS = 4.0
CONTACT_BALL_REACH = 4  # frames from the hit to take the ball's place at contact
SEEN_WRIST_OFFSETS = (-1, 1, -2, 2, -3, 3)  # frames tried for a seen racket wrist
# An overhead's racket wrist reaches its shoulder's height in the swing (41 of
# 42 labelled overheads, from -0.05 body heights over the shoulder up).
OVERHEAD_MIN_WRIST = -0.05
# And it is hit from above: at contact the wrist is at most this far under the
# nose, in body heights (34 of 36 labelled overheads; no lob or ground stroke).
OVERHEAD_MIN_CONTACT = -0.3
# A lob climbs: the ball up this share of the picture within RISE_SECONDS of a
# hit that is not an overhead (8 of 14 labelled lobs with the ball seen, 1 of
# 60 other ground strokes, volleys and serves).
LOB_MIN_RISE = 0.4
# A forehand's wrist is out on the racket side by at least this, in body
# heights. The arm hangs on that side, so a wrist only just past the centre
# line is in front of the body: a backhand (labelled ground strokes and
# volleys: backhands up to 0.16, all but one under 0.05; forehands from 0.15).
FOREHAND_MIN_SIDE = 0.13
# A serve is the first hit of a point: the ball was not past the net for more
# than this of the FAR_SECONDS before it (all 10 labelled phone serves, and the
# 5 on the edited test video counted from its cuts; 1 of 107 other hits), and
# the wrist is not up at the head (that one: an overhead).
SERVE_MAX_FAR_SECONDS = 0.3
SERVE_MAX_WRIST = -0.1
# A volley is hit before the ball bounces, and a serve starts the point: a
# bounce found this close before the hit rules both out. The event model's
# bounces came this close before 0 of 27 labelled volleys on the phone clips
# and 1 of 12 on the test video, and before about half the ground strokes and
# lobs. No bounce found says little: half the real ones are missed.
BOUNCE_BEFORE_SECONDS = 1.0
OWN_HIT_FRAMES = 4  # a bounce this close to the hit is the hit itself, misread


def bounce_seconds(bounces, hit_frame: int, fps: float) -> float:
    """Seconds from the last bounce found before a hit to the hit; nan if none."""
    before = [f for f in bounces if f < hit_frame - OWN_HIT_FRAMES]
    return (hit_frame - max(before)) / fps if before else np.nan


Ball = Mapping[int, tuple[float, float]]  # frame -> the ball's (x, y), where seen


def ball_features(
    ball: Ball | None,
    hit_frame: int,
    fps: float,
    image_height: int,
    contact: PoseFrame | None = None,
    net_y: float | None = None,
) -> np.ndarray:
    """The ball's features around a hit, in the order of BALL_FEATURE_NAMES; nan
    where the ball was not seen. ``contact`` is the hitter's pose at the hit,
    ``net_y`` the foot of the net in the picture."""
    features = dict.fromkeys(BALL_FEATURE_NAMES, np.nan)
    if not ball:
        return np.array([features[name] for name in BALL_FEATURE_NAMES])
    reach = round(BALL_REACH_SECONDS * fps)
    after = [f for f in range(hit_frame + 1, hit_frame + reach + 1) if f in ball]
    before = [f for f in range(hit_frame - reach, hit_frame) if f in ball]
    out = _ball_velocity(ball, after[:BALL_PATH_POINTS], fps, image_height)
    into = _ball_velocity(ball, before[-BALL_PATH_POINTS:], fps, image_height)
    if out is not None:
        features["ball_out_dy"] = out[1]
        features["ball_out_speed"] = float(np.hypot(*out))
    if into is not None:
        features["ball_in_dy"] = into[1]
        features["ball_in_speed"] = float(np.hypot(*into))
    near = range(hit_frame - CONTACT_BALL_REACH, hit_frame + CONTACT_BALL_REACH + 1)
    seen_near = [f for f in near if f in ball]
    if seen_near:
        at = ball[min(seen_near, key=lambda f: abs(f - hit_frame))]
        later = [
            ball[f][1]
            for f in range(hit_frame + 1, hit_frame + round(RISE_SECONDS * fps))
            if f in ball
        ]
        if later:
            features["ball_rise"] = float((at[1] - min(later)) / image_height)
        if contact is not None and contact.scores[NOSE] >= MIN_SCORE:
            up = contact.points[NOSE][1] - at[1]
            features["ball_over_head"] = float(up / _box_height(contact))
    features["ball_followed"] = _followed_seconds(ball, hit_frame, fps)
    if net_y is not None:
        back = range(hit_frame - round(FAR_SECONDS * fps), hit_frame)
        features["ball_far_seconds"] = (
            sum(ball[f][1] < net_y for f in back if f in ball) / fps
        )
    return np.array([features[name] for name in BALL_FEATURE_NAMES])


def _ball_velocity(ball: Ball, frames: list[int], fps: float, image_height: int):
    if len(frames) < 2:
        return None
    first, last = ball[frames[0]], ball[frames[-1]]
    scale = fps / (frames[-1] - frames[0]) / image_height
    return (last[0] - first[0]) * scale, (last[1] - first[1]) * scale


def _followed_seconds(ball: Ball, hit_frame: int, fps: float) -> float:
    """How long the ball had been followed when it was hit: back from the hit to
    the first stretch of FOLLOWED_GAP_SECONDS without it."""
    gap = round(FOLLOWED_GAP_SECONDS * fps)
    limit = round(FOLLOWED_MAX_SECONDS * fps)
    frame = hit_frame
    while hit_frame - frame < limit:
        back = next(
            (f for f in range(frame - 1, frame - gap - 1, -1) if f in ball), None
        )
        if back is None:
            break
        frame = back
    return min(hit_frame - frame, limit) / fps


def hit_inputs(
    poses: Mapping[int, PoseFrame],
    hit_frame: int,
    fps: float,
    image_height: int,
    estimate: HomographyEstimate | None = None,
    ball: Ball | None = None,
    racket_hand: str | None = RACKET_HAND,
) -> np.ndarray | None:
    """The hitter's and the ball's features around a hit, in the order of
    INPUT_NAMES; None if no pose is near the hit."""
    pose = hit_features(poses, hit_frame, fps, image_height, estimate, racket_hand)
    if pose is None:
        return None
    side = FEATURE_NAMES.index("wrist_side")
    for offset in SEEN_WRIST_OFFSETS:
        if not np.isnan(pose[side]):
            break
        # The racket wrist blurs out at contact: read the pose a frame or two off.
        near = hit_features(
            poses, hit_frame + offset, fps, image_height, estimate, racket_hand
        )
        if near is not None and not np.isnan(near[side]):
            pose = near
    contact = poses[_nearest_frame(poses, hit_frame, CONTACT_REACH)]
    net_y = None
    if estimate is not None:  # the middle of the net, as court_depth's 0.5
        net = estimate.template_to_image @ np.array([0.5, 0.5, 1.0])
        net_y = float(net[1] / net[2])
    around = ball_features(ball, hit_frame, fps, image_height, contact, net_y)
    return np.concatenate([pose, around])


# Where the racket hand is around the head at contact, as on a clock seen from
# behind the player: 12 straight above, 3 out to the racket side. A player's
# rule of thumb for the overheads: a rulo from about 11, a smash from 12, a
# bandeja from 1 to 2, a vibora from 2 to 3. Measured at the wrist, not the
# racket head, the labelled overheads sit later: smashes about 12, bandejas
# 1 to 4 (middle 2.4), viboras 2.3 to 3.4, so the last line is drawn at 2.2.
RULO_BEFORE_HOURS = -0.5
SMASH_BEFORE_HOURS = 0.75
BANDEJA_BEFORE_HOURS = 2.2


def clock_hours(features: np.ndarray) -> float:
    """The racket wrist's place around the head at contact, in clock hours from
    12 towards the racket side (11 o'clock is -1); nan if the wrist is hidden."""
    up = features[FEATURE_NAMES.index("wrist_over_head")]
    side = _racket_side(features)
    if np.isnan(up) or np.isnan(side):
        return np.nan
    return float(np.degrees(np.arctan2(side, up)) / 30)


def _racket_side(features: np.ndarray) -> float:
    """How far the racket wrist is out on its own side of the body; negative
    across the body. A left-hander's is mirrored."""
    side = features[FEATURE_NAMES.index("wrist_side")]
    right_handed = features[FEATURE_NAMES.index("right_wrist_hits")] != 0
    return side if right_handed else -side


def pick_group(
    classes, probabilities, features: np.ndarray, bounce: float = np.nan
) -> tuple[str, float]:
    """The model's most likely group and how likely it thinks it is, after a
    player's rules: no overhead where the racket wrist never came up to the
    shoulder or was well under the head at contact; no volley or serve where
    the ball bounced just before (``bounce``, from bounce_seconds); a serve
    where no rally was on; a lob where the ball climbs."""
    highest = features[FEATURE_NAMES.index("wrist_highest")]
    contact = features[FEATURE_NAMES.index("wrist_over_head")]
    allowed = np.ones(len(classes), bool)
    bounced = not np.isnan(bounce) and bounce <= BOUNCE_BEFORE_SECONDS
    if bounced:
        allowed = np.array([c not in ("volley", "serve") for c in classes])
    low = not np.isnan(contact) and contact < OVERHEAD_MIN_CONTACT
    if low or (not np.isnan(highest) and highest < OVERHEAD_MIN_WRIST):
        allowed &= np.array([c != "overhead" for c in classes])
    with_ball = len(features) == len(INPUT_NAMES)
    far = features[INPUT_NAMES.index("ball_far_seconds")] if with_ball else np.nan
    if not np.isnan(far) and "serve" in classes:
        serve = list(classes).index("serve")
        if far >= SERVE_MAX_FAR_SECONDS:
            allowed[serve] = False  # a rally was on: not the first hit
        elif not contact > SERVE_MAX_WRIST and not bounced:
            return "serve", float(max(probabilities[serve], probabilities.max()))
    best = int(np.argmax(np.where(allowed, probabilities, -1.0)))
    group, likely = str(classes[best]), float(probabilities[best])
    climbs = with_ball and (features[INPUT_NAMES.index("ball_rise")] >= LOB_MIN_RISE)
    if climbs and group != "overhead" and "lob" in classes:
        lob = float(probabilities[list(classes).index("lob")])
        return "lob", max(lob, likely)
    return group, likely


def exact_stroke(
    group: str, features: np.ndarray, ball: float = np.nan
) -> tuple[str, str]:
    """The stroke inside a group, by a player's rules, and what said the side.

    The side of the body is the racket wrist's where it is seen ("racket"); else
    the ball's at contact (``ball``, from ball_side); else the backhand
    ("hidden"): the wrist is hidden on 14 of 21 labelled backhands, the arm
    across the body, and on 5 of 30 forehands. An overhead is named by the
    clock. A lob or a serve has no side. A bajada is not told from the other
    overheads here: nothing says yet that the ball came off the glass.
    """
    side, source = _racket_side(features), "racket"
    if np.isnan(side):
        right_handed = features[FEATURE_NAMES.index("right_wrist_hits")] != 0
        side, source = (ball if right_handed else -ball), "ball"
    if np.isnan(side):
        side, source = -1.0, "hidden"
    forehand = side >= (FOREHAND_MIN_SIDE if source == "racket" else 0.0)
    if group == "ground_stroke":
        return ("forehand" if forehand else "backhand"), source
    if group == "volley":
        return ("forehand_volley" if forehand else "backhand_volley"), source
    if group == "overhead":
        hours = clock_hours(features)
        if np.isnan(hours):
            return "bandeja", "hidden"  # the commonest; the caption says overhead
        if hours < RULO_BEFORE_HOURS:
            return "rulo", "racket"
        if hours < SMASH_BEFORE_HOURS:
            return "smash", "racket"
        return ("bandeja" if hours < BANDEJA_BEFORE_HOURS else "vibora"), "racket"
    by_group = {"lob": "lob", "serve": "serve", "soft": "drop_shot", "other": "glass"}
    return by_group[group], "none"


def miss_level(true: str, predicted: str, group_of: Mapping[str, str]) -> str:
    """How wrong a named stroke is: "right"; "close", another stroke of the same
    group (a vibora for a bandeja); or "bad", another group or the wrong side of
    the body (a backhand for a forehand)."""
    if true == predicted:
        return "right"
    sides = {true in FOREHAND_SIDE, predicted in FOREHAND_SIDE}
    sided = (true in FOREHAND_SIDE | BACKHAND_SIDE) and (
        predicted in FOREHAND_SIDE | BACKHAND_SIDE
    )
    swapped = sided and len(sides) == 2
    return "close" if group_of[true] == group_of[predicted] and not swapped else "bad"
