import numpy as np
import pytest

from courtvision.analytics.shot_types import (
    FEATURE_NAMES,
    LEFT_WRIST,
    RIGHT_WRIST,
    PoseFrame,
    hit_features,
    pick_stroke,
)

FPS = 30.0
HIT = 20


def swing(fast_wrist: int) -> dict[int, PoseFrame]:
    """A player standing still while one wrist sweeps fast and the other slowly."""
    poses = {}
    for frame in range(0, 40):
        points = np.zeros((17, 2), np.float32)
        points[:, 0], points[:, 1] = 500.0, 300.0
        points[0] = (500, 120)  # nose
        points[5], points[6] = (470, 170), (530, 170)  # shoulders
        points[7], points[8] = (450, 230), (550, 230)  # elbows
        points[11], points[12] = (480, 320), (520, 320)  # hips
        slow = LEFT_WRIST if fast_wrist == RIGHT_WRIST else RIGHT_WRIST
        points[fast_wrist] = (500 + 20 * (frame - HIT), 200)
        points[slow] = (500 + 2 * (frame - HIT), 250)
        poses[frame] = PoseFrame(
            np.array([400, 100, 600, 500], np.float32), points, np.ones(17)
        )
    return poses


def feature(features: np.ndarray, name: str) -> float:
    return float(features[FEATURE_NAMES.index(name)])


def test_racket_hand_is_measured_even_when_the_free_arm_is_faster():
    # A víbora: the free (left) arm swings harder than the racket arm.
    features = hit_features(swing(LEFT_WRIST), HIT, FPS, 1080, racket_hand="right")
    assert feature(features, "right_wrist_hits") == 1.0
    assert feature(features, "wrist_side") == pytest.approx(0.0, abs=1e-6)


def test_without_a_racket_hand_the_faster_wrist_is_measured():
    features = hit_features(swing(LEFT_WRIST), HIT, FPS, 1080, racket_hand=None)
    assert feature(features, "right_wrist_hits") == 0.0


def test_left_handed_player_uses_the_left_wrist():
    features = hit_features(swing(RIGHT_WRIST), HIT, FPS, 1080, racket_hand="left")
    assert feature(features, "right_wrist_hits") == 0.0


def test_unknown_racket_hand_is_refused():
    with pytest.raises(ValueError):
        hit_features(swing(RIGHT_WRIST), HIT, FPS, 1080, racket_hand="both")


def side_features(wrist_side: float) -> np.ndarray:
    features = np.full(len(FEATURE_NAMES), np.nan)
    features[FEATURE_NAMES.index("wrist_side")] = wrist_side
    return features


def test_racket_on_the_right_rules_out_backhand_strokes():
    classes = np.array(["backhand_volley", "forehand_volley", "lob"])
    stroke, sure, _ = pick_stroke(
        classes, np.array([0.7, 0.2, 0.1]), side_features(0.4)
    )
    assert (stroke, sure) == ("forehand_volley", 0.2)


def test_racket_on_the_left_rules_out_forehand_strokes_but_not_a_lob():
    classes = np.array(["backhand_volley", "vibora", "lob"])
    stroke, _, _ = pick_stroke(classes, np.array([0.1, 0.6, 0.3]), side_features(-0.3))
    assert stroke == "lob"


def test_hidden_racket_wrist_leaves_the_model_to_decide():
    classes = np.array(["backhand_volley", "forehand_volley"])
    stroke, _, _ = pick_stroke(classes, np.array([0.7, 0.3]), side_features(np.nan))
    assert stroke == "backhand_volley"


def test_hidden_racket_wrist_takes_the_side_from_the_ball():
    classes = np.array(["backhand_volley", "forehand_volley"])
    probabilities = np.array([0.7, 0.3])
    stroke, _, source = pick_stroke(
        classes, probabilities, side_features(np.nan), ball=0.5
    )
    assert (stroke, source) == ("forehand_volley", "ball")


def test_racket_wrist_wins_over_the_ball():
    classes = np.array(["backhand_volley", "forehand_volley"])
    probabilities = np.array([0.3, 0.7])
    stroke, _, source = pick_stroke(
        classes, probabilities, side_features(-0.2), ball=0.5
    )
    assert (stroke, source) == ("backhand_volley", "racket")
