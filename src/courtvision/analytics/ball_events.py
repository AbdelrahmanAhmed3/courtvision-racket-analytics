"""Impacts and bounces from the ball track, decided by a small model.

Candidates (``ball_track.event_candidates``) are moments where something may
have happened. Each gets the numbers in ``FEATURES`` from the ball track, the
player boxes and the court; boosted decision trees trained on the labelled
videos (``scripts/train_event_classifier.py``) say which event it was, if any.
The trees ship as JSON and are walked with numpy, so running them needs no
scikit-learn. Impacts a few frames apart are one hit found twice and count once.
Results: reports/ball_events.md and reports/ball_tracker.md.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import numpy as np

from courtvision.analytics.ball_track import (
    event_candidates,
    split_into_tracklets,
    turn_angle,
)
from courtvision.calibration.homography import HomographyEstimate, project_image_points
from courtvision.detectors.base import Detection
from courtvision.detectors.tracknet_adapter import BallPoint

PlayersByFrame = Mapping[int, Sequence[tuple[int, Detection]]]

# Speeds are in picture heights per second and the windows below in seconds, so
# the inputs don't change with the picture's size or the frame rate (#94). The
# windows are the frame counts first used at 25 fps.
FEATURES = (
    "speed_in",  # over the last VELOCITY_SECONDS of positions up to REACH before
    "speed_out",  # over the first VELOCITY_SECONDS of positions up to REACH after
    "turn_degrees",  # between the directions before and after
    "dy_in",  # vertical speed before (positive: down the image)
    "dy_out",
    "hidden_share",  # share of frames within HIDDEN_SECONDS without a ball
    "player_distance",  # ball to nearest player box, in box heights
    "box_y",  # height in that box: 0 at the head, 1 at the feet
    "box_x",  # across that box: 0 at its middle, ±0.5 at its sides
    "court_y",  # along the court, 0 at the far baseline, 1 at the near one
    "net_distance",  # |court_y - 0.5|
    "on_court",  # 1 if the ball projects inside the court (not beside it)
    "crosses_net",  # 1 if the ball is on the other half 3-20 frames later
    "court_y_change",  # court_y 3-20 frames later minus 3-15 frames before
)
NONE = "none"
REACH_SECONDS = 0.4  # how far from the candidate to look for the ball's path
VELOCITY_SECONDS = 0.12  # the stretch of path a direction is measured over
HIDDEN_SECONDS = 0.12
NEAREST_SECONDS = 0.16  # the ball position taken for the player and court inputs
EARLY_SECONDS = (0.6, 0.12)  # court_y before the candidate, from and to
LATE_SECONDS = (0.12, 0.8)  # court_y after it
DEFAULT_MODEL_PATH = Path(__file__).with_name("ball_events_model.json")


@dataclass(frozen=True)
class Candidate:
    frame: int
    features: tuple[float, ...]  # in the order of FEATURES; nan when unknown
    nearest_track_id: int | None  # the player nearest the ball, if any is seen


@dataclass(frozen=True)
class BallEvent:
    kind: str  # "impact" or "bounce"; wall rebounds are not learned yet (#74)
    frame: int
    track_id: int | None  # for an impact, the player nearest the ball
    confidence: float | None = None  # the model's probability of this kind


@dataclass(frozen=True)
class EventModel:
    """Boosted decision trees over FEATURES, as exported by the training script.

    Every tree adds a score to one class; the class with the highest total wins.
    The nodes of all the trees are stored in flat arrays: a split sends a row
    left when its feature is at most the threshold, and a missing number the
    way the training data's missing numbers went (or the busier way if it had
    none). The scores are added in scikit-learn's order, so the answers match
    its own exactly.
    """

    classes: tuple[str, ...]
    baseline: np.ndarray  # the starting score of each class
    roots: np.ndarray  # the first node of each tree; tree i scores class i % classes
    feature: np.ndarray  # per node; -1 for a leaf
    threshold: np.ndarray
    missing_left: np.ndarray  # 1 if a missing number goes left
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray  # a leaf's score

    def scores(self, rows: np.ndarray) -> np.ndarray:
        """Each row's total score for each class."""
        rows = np.atleast_2d(np.asarray(rows, dtype=float))
        everyone = np.arange(len(rows))
        scores = np.zeros((len(rows), len(self.classes))) + self.baseline
        for tree, root in enumerate(self.roots):
            node = np.full(len(rows), root)
            while (split := self.feature[node] >= 0).any():
                number = rows[everyone, np.where(split, self.feature[node], 0)]
                go_left = np.where(
                    np.isnan(number),
                    self.missing_left[node] == 1,
                    number <= self.threshold[node],
                )
                child = np.where(go_left, self.left[node], self.right[node])
                node = np.where(split, child, node)
            scores[:, tree % len(self.classes)] += self.value[node]
        return scores

    def probabilities(self, rows: np.ndarray) -> np.ndarray:
        """Each row's probability of each class, as scikit-learn's predict_proba."""
        scores = self.scores(rows)
        exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def predict(self, rows: np.ndarray) -> list[str]:
        return [self.classes[i] for i in self.scores(rows).argmax(axis=1)]

    @classmethod
    def from_scikit_learn(cls, model) -> EventModel:
        """Export a fitted HistGradientBoostingClassifier.

        Reads scikit-learn's private tree arrays; the tests check that the
        answers still match when scikit-learn is upgraded.
        """
        nodes, roots = [], []
        for iteration in model._predictors:
            if len(iteration) != len(model.classes_):
                raise ValueError("Expected one tree per class in each iteration")
            for tree in iteration:
                if tree.nodes["is_categorical"].any():
                    raise ValueError("Categorical splits are not supported")
                offset = sum(len(n) for n in nodes)
                roots.append(offset)
                tree_nodes = tree.nodes.copy()
                tree_nodes["left"] += offset
                tree_nodes["right"] += offset
                nodes.append(tree_nodes)
        nodes = np.concatenate(nodes)
        leaf = nodes["is_leaf"] == 1
        return cls(
            classes=tuple(str(c) for c in model.classes_),
            baseline=np.asarray(model._baseline_prediction, dtype=float).ravel(),
            roots=np.array(roots),
            feature=np.where(leaf, -1, nodes["feature_idx"]),
            threshold=np.where(leaf, 0.0, nodes["num_threshold"]),
            missing_left=np.where(leaf, 0, nodes["missing_go_to_left"]),
            left=np.where(leaf, 0, nodes["left"]),
            right=np.where(leaf, 0, nodes["right"]),
            value=np.where(leaf, nodes["value"], 0.0),
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> EventModel:
        data = json.loads(Path(path).read_text())
        if tuple(data["features"]) != FEATURES:
            raise ValueError("The model was trained on different features")
        return cls(
            classes=tuple(data["classes"]),
            baseline=np.array(data["baseline"], dtype=float),
            **{key: np.array(data[key], dtype=int) for key in _NODE_INTEGERS},
            **{key: np.array(data[key], dtype=float) for key in _NODE_NUMBERS},
        )

    def save(self, path: str | Path, about: str = "") -> None:
        data = {
            "about": about,
            "features": list(FEATURES),
            "classes": list(self.classes),
            "baseline": self.baseline.tolist(),
        }
        data |= {key: getattr(self, key).tolist() for key in _NODE_INTEGERS}
        data |= {key: getattr(self, key).tolist() for key in _NODE_NUMBERS}
        Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n")


_NODE_INTEGERS = ("roots", "feature", "missing_left", "left", "right")
_NODE_NUMBERS = ("threshold", "value")


def detect_ball_events(
    ball_points: Iterable[BallPoint],
    players_by_frame: PlayersByFrame,
    estimate: HomographyEstimate,
    fps: float,
    image_height: int,
    model: EventModel | None = None,
) -> list[BallEvent]:
    """Every candidate the model calls an impact or a bounce, one per hit."""
    candidates = candidate_features(
        ball_points, players_by_frame, estimate, fps, image_height
    )
    if not candidates:
        return []
    model = model or EventModel.load()
    probabilities = model.probabilities(np.array([c.features for c in candidates]))
    events = []
    for candidate, row in zip(candidates, probabilities, strict=True):
        kind = model.classes[row.argmax()]
        if kind != NONE:
            track_id = candidate.nearest_track_id if kind == "impact" else None
            events.append(BallEvent(kind, candidate.frame, track_id, float(row.max())))
    return merge_close_impacts(events, fps)


# Nobody hits twice in a fifth of a second, and the ball cannot travel between
# two players that fast: labelled hits are at least 0.32 s apart. Closer impacts
# are one hit found twice.
SAME_HIT_SECONDS = 0.2


def merge_close_impacts(
    events: Iterable[BallEvent], fps: float, within_seconds: float = SAME_HIT_SECONDS
) -> list[BallEvent]:
    """Impacts within ``within_seconds`` of the one before are one hit.

    The model often fires twice for one hit, a few frames apart. The impact it is
    surest of is kept (the first, if it is equally sure). Keeping the first or the
    last instead each did well on one labelled video and badly on the other
    (reports/ball_tracker.md). Bounces are left alone.
    """
    within = round(within_seconds * fps)
    events = list(events)
    runs: list[list[BallEvent]] = []
    impacts = sorted((e for e in events if e.kind == "impact"), key=_frame)
    for impact in impacts:
        if runs and impact.frame - runs[-1][-1].frame <= within:
            runs[-1].append(impact)
        else:
            runs.append([impact])
    kept = [max(run, key=lambda impact: impact.confidence or 0.0) for run in runs]
    others = [event for event in events if event.kind != "impact"]
    return sorted(kept + others, key=_frame)


def _frame(event: BallEvent) -> int:
    return event.frame


def candidate_features(
    ball_points: Iterable[BallPoint],
    players_by_frame: PlayersByFrame,
    estimate: HomographyEstimate,
    fps: float,
    image_height: int,
) -> list[Candidate]:
    """FEATURES for every event candidate in a camera shot."""
    points = list(ball_points)
    clean = {
        point.frame: point
        for tracklet in split_into_tracklets(points)
        if len(tracklet) >= 3
        for point in tracklet
    }

    def court(point: BallPoint) -> tuple[float, float]:
        x, y = project_image_points(np.float32([[point.x, point.y]]), estimate)[0]
        return float(x), float(y)

    def frames(seconds: float) -> int:
        return round(seconds * fps)

    reach, hidden, nearest = (
        frames(REACH_SECONDS),
        frames(HIDDEN_SECONDS),
        frames(NEAREST_SECONDS),
    )
    span = frames(VELOCITY_SECONDS)
    to_heights_per_second = fps / image_height
    candidates = []
    for frame in event_candidates(points, players_by_frame):
        values = dict.fromkeys(FEATURES, np.nan)
        # After a hidden gap the nearest positions can be several frames away.
        before = [clean[f] for f in range(frame - reach, frame + 1) if f in clean]
        after = [clean[f] for f in range(frame, frame + reach + 1) if f in clean]
        incoming = _velocity(before[-(span + 1) :], to_heights_per_second)
        outgoing = _velocity(after[: span + 1], to_heights_per_second)
        if incoming:
            values["speed_in"], values["dy_in"] = hypot(*incoming), incoming[1]
        if outgoing:
            values["speed_out"], values["dy_out"] = hypot(*outgoing), outgoing[1]
        if incoming and outgoing:
            values["turn_degrees"] = turn_angle(incoming, outgoing)
        window = range(frame - hidden, frame + hidden + 1)
        values["hidden_share"] = sum(f not in clean for f in window) / len(window)
        track_id = None
        nearby = [
            clean[f] for f in range(frame - nearest, frame + nearest + 1) if f in clean
        ]
        if nearby:
            ball = min(nearby, key=lambda point: abs(point.frame - frame))
            if players_by_frame.get(ball.frame):
                track_id = _player_features(values, ball, players_by_frame[ball.frame])
            court_x, court_y = court(ball)
            values["court_y"], values["net_distance"] = court_y, abs(court_y - 0.5)
            inside = -0.05 <= court_x <= 1.05 and -0.05 <= court_y <= 1.05
            values["on_court"] = float(inside)
            early = [
                court(clean[f])[1]
                for f in range(
                    frame - frames(EARLY_SECONDS[0]),
                    frame - frames(EARLY_SECONDS[1]) + 1,
                )
                if f in clean
            ]
            late = [
                court(clean[f])[1]
                for f in range(
                    frame + frames(LATE_SECONDS[0]), frame + frames(LATE_SECONDS[1]) + 1
                )
                if f in clean
            ]
            if early and late:
                early_y, late_y = float(np.median(early)), float(np.median(late))
                values["crosses_net"] = float((early_y - 0.5) * (late_y - 0.5) < 0)
                values["court_y_change"] = late_y - early_y
        features = tuple(float(values[name]) for name in FEATURES)
        candidates.append(Candidate(frame, features, track_id))
    return candidates


def _velocity(points: list[BallPoint], scale: float) -> tuple[float, float] | None:
    """Pixels per frame between the first and last point, times scale."""
    if len(points) < 2:
        return None
    first, last = points[0], points[-1]
    frames = (last.frame - first.frame) / scale
    return ((last.x - first.x) / frames, (last.y - first.y) / frames)


def _player_features(
    values: dict, ball: BallPoint, players: Sequence[tuple[int, Detection]]
) -> int:
    """Fill the player features from the box nearest the ball; return its ID."""

    def gap(box: Detection) -> float:
        return hypot(
            max(box.x1 - ball.x, 0, ball.x - box.x2),
            max(box.y1 - ball.y, 0, ball.y - box.y2),
        )

    track_id, box = min(players, key=lambda player: gap(player[1]))
    height, width = box.y2 - box.y1, box.x2 - box.x1
    values["player_distance"] = gap(box) / height
    values["box_y"] = (ball.y - box.y1) / height
    values["box_x"] = (ball.x - (box.x1 + box.x2) / 2) / width
    return track_id


# The same exchange: a deep lob takes about 2 to 2.5 s to reach the other team.
MAX_EXCHANGE_SECONDS = 3.0


@dataclass(frozen=True)
class Shot:
    """One impact and what followed it, up to the next impact if any.

    Court distance and speed are measured on the floor plane between the ball's
    projected positions at the impact and at the receive (or the bounce when
    nobody receives). The ball's height is not modelled, so they are an
    approximation, not the ball's true speed.
    """

    frame: int  # the impact
    hitter_track_id: int | None
    receiver_track_id: int | None  # who hits it next, if anyone does
    receive_frame: int | None
    bounce_frame: int | None  # the first bounce after the impact, if any
    distance_m: float | None
    duration_seconds: float | None
    court_speed_kmh: float | None  # approximate: floor-plane distance over time


# The longest a ball can travel along a padel court floor: corner to corner.
COURT_DIAGONAL_M = hypot(10.0, 20.0)


def has_credible_speed(shot: Shot, teams: Mapping[int, str] | None = None) -> bool:
    """Whether a shot's speed is worth showing, or comes from a wrong pair.

    Partners never hit in turn, so a shot "received" by the hitter's own team
    pairs two impacts of which one is false; so does a receiving impact with no
    player near it. A floor distance longer than the court's diagonal means the
    ball was in the air and projected far off the court, or the impacts are
    mismatched. Either way the speed means nothing. A shot timed to its bounce,
    with nobody receiving it, keeps its speed.
    """
    if shot.court_speed_kmh is None:
        return False
    if shot.receive_frame is not None and shot.receiver_track_id is None:
        return False
    if shot.distance_m is not None and shot.distance_m > COURT_DIAGONAL_M:
        return False
    teams = teams or {}
    hitter = teams.get(shot.hitter_track_id)
    return hitter is None or hitter != teams.get(shot.receiver_track_id)


def shots_from_events(
    events: Iterable[BallEvent],
    ball_points: Iterable[BallPoint],
    estimate: HomographyEstimate,
    fps: float,
    court_width_m: float = 10.0,
    court_length_m: float = 20.0,
) -> list[Shot]:
    """A shot for every impact, paired with the next impact of the exchange."""
    events = sorted(events, key=lambda event: event.frame)
    impacts = [event for event in events if event.kind == "impact"]
    bounces = [event.frame for event in events if event.kind == "bounce"]
    visible = {point.frame: point for point in ball_points if point.visible}
    longest = round(MAX_EXCHANGE_SECONDS * fps)

    def court_position(frame: int) -> tuple[float, float] | None:
        nearby = [visible[f] for f in range(frame - 4, frame + 5) if f in visible]
        if not nearby:
            return None
        ball = min(nearby, key=lambda point: abs(point.frame - frame))
        x, y = project_image_points(np.float32([[ball.x, ball.y]]), estimate)[0]
        return float(x) * court_width_m, float(y) * court_length_m

    shots = []
    for index, impact in enumerate(impacts):
        after = impacts[index + 1] if index + 1 < len(impacts) else None
        if after is not None and after.frame - impact.frame > longest:
            after = None  # a new point, not this exchange
        end = after.frame if after else impact.frame + longest
        bounce = next((f for f in bounces if impact.frame < f < end), None)
        target = after.frame if after else bounce
        distance = duration = speed = None
        start_position = court_position(impact.frame)
        end_position = court_position(target) if target is not None else None
        if start_position and end_position and target > impact.frame:
            distance = hypot(
                end_position[0] - start_position[0],
                end_position[1] - start_position[1],
            )
            duration = (target - impact.frame) / fps
            speed = distance / duration * 3.6
        shots.append(
            Shot(
                frame=impact.frame,
                hitter_track_id=impact.track_id,
                receiver_track_id=after.track_id if after else None,
                receive_frame=after.frame if after else None,
                bounce_frame=bounce,
                distance_m=distance,
                duration_seconds=duration,
                court_speed_kmh=speed,
            )
        )
    return shots
