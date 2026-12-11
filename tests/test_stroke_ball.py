import numpy as np
import pytest

from courtvision.analytics.shot_types import (
    BALL_FEATURE_NAMES,
    FEATURE_NAMES,
    INPUT_NAMES,
    PoseFrame,
    ball_features,
    bounce_seconds,
    clock_hours,
    exact_stroke,
    hit_inputs,
    pick_group,
)

FPS = 30.0
HEIGHT = 1000
HIT = 100


def named(values: np.ndarray) -> dict[str, float]:
    return dict(zip(BALL_FEATURE_NAMES, values, strict=True))


def ball_path(before_dy: float, after_dy: float, first: int = 80, last: int = 120):
    """The ball at (500, 500) on the hit, moving by dy pixels a frame."""
    return {
        f: (500.0, 500.0 + (before_dy if f < HIT else after_dy) * (f - HIT))
        for f in range(first, last + 1)
    }


def pose_features(up: float, side: float, right_handed: bool = True) -> np.ndarray:
    """Pose features with the racket wrist up over the nose and side of the body."""
    features = np.full(len(FEATURE_NAMES), np.nan)
    features[FEATURE_NAMES.index("wrist_over_head")] = up
    features[FEATURE_NAMES.index("wrist_side")] = side
    features[FEATURE_NAMES.index("right_wrist_hits")] = float(right_handed)
    return features


def standing() -> PoseFrame:
    points = np.full((17, 2), 500.0, np.float32)
    points[0] = (500, 400)  # nose
    return PoseFrame(np.array([450.0, 380, 550, 780]), points, np.ones(17))


def test_a_ball_that_climbs_after_the_hit_has_a_rise_and_goes_up():
    lob = named(ball_features(ball_path(5, -20), HIT, FPS, HEIGHT))
    flat = named(ball_features(ball_path(5, -1), HIT, FPS, HEIGHT))
    assert lob["ball_out_dy"] == pytest.approx(-20 * FPS / HEIGHT)
    assert lob["ball_rise"] > 0.3 > flat["ball_rise"] > 0
    assert lob["ball_in_dy"] == pytest.approx(5 * FPS / HEIGHT)


def test_a_serve_has_no_ball_followed_before_it():
    serve = named(ball_features(ball_path(0, -5, first=HIT), HIT, FPS, HEIGHT))
    rally = named(ball_features(ball_path(5, -5, first=10), HIT, FPS, HEIGHT))
    assert serve["ball_followed"] == 0
    assert rally["ball_followed"] == pytest.approx(3.0)


def test_a_short_gap_does_not_end_the_following_but_a_long_one_does():
    ball = ball_path(5, -5, first=10)
    short = {f: p for f, p in ball.items() if not 60 <= f < 70}  # a third of a second
    long = {f: p for f, p in ball.items() if not 60 <= f < 80}  # two thirds
    assert named(ball_features(short, HIT, FPS, HEIGHT))[
        "ball_followed"
    ] == pytest.approx(3.0)
    assert named(ball_features(long, HIT, FPS, HEIGHT))[
        "ball_followed"
    ] == pytest.approx(20 / FPS)


def test_the_ball_over_the_head_at_contact_is_in_body_heights():
    ball = {f: (500.0, 200.0) for f in range(90, 110)}  # 200 px above the nose
    features = named(ball_features(ball, HIT, FPS, HEIGHT, standing()))
    assert features["ball_over_head"] == pytest.approx(0.5)  # the box is 400 high


def test_no_ball_gives_no_ball_features_and_the_pose_ones_stay():
    assert np.isnan(ball_features(None, HIT, FPS, HEIGHT)).all()
    assert np.isnan(ball_features({}, HIT, FPS, HEIGHT)).all()
    inputs = hit_inputs({HIT: standing()}, HIT, FPS, HEIGHT)
    assert len(inputs) == len(INPUT_NAMES)
    assert np.isnan(inputs[len(FEATURE_NAMES) :]).all()


def test_the_clock_is_twelve_overhead_and_three_out_to_the_racket_side():
    assert clock_hours(pose_features(up=0.3, side=0.0)) == pytest.approx(0)
    assert clock_hours(pose_features(up=0.0, side=0.3)) == pytest.approx(3)
    assert clock_hours(pose_features(up=0.3, side=-0.3)) == pytest.approx(-1.5)
    assert np.isnan(clock_hours(pose_features(up=np.nan, side=0.3)))


def test_a_left_handers_clock_is_mirrored():
    left = pose_features(up=0.0, side=-0.3, right_handed=False)
    assert clock_hours(left) == pytest.approx(3)


@pytest.mark.parametrize(
    ("up", "side", "stroke"),
    [
        (0.3, -0.3, "rulo"),  # about half past ten
        (0.3, 0.02, "smash"),  # twelve
        (0.3, 0.3, "bandeja"),  # half past one
        (0.1, 0.3, "vibora"),  # about half past two
    ],
)
def test_an_overhead_is_named_by_the_clock(up, side, stroke):
    assert exact_stroke("overhead", pose_features(up, side)) == (stroke, "racket")


def test_the_side_of_the_body_names_the_ground_stroke_and_the_volley():
    right, left = pose_features(0.0, 0.2), pose_features(0.0, -0.2)
    assert exact_stroke("ground_stroke", right) == ("forehand", "racket")
    assert exact_stroke("ground_stroke", left) == ("backhand", "racket")
    assert exact_stroke("volley", right) == ("forehand_volley", "racket")
    assert exact_stroke("volley", left) == ("backhand_volley", "racket")


def test_a_left_hander_hits_a_forehand_on_the_left():
    left_hander = pose_features(0.0, -0.2, right_handed=False)
    assert exact_stroke("ground_stroke", left_hander)[0] == "forehand"


def test_a_hidden_wrist_takes_the_balls_side_and_without_it_is_a_backhand():
    hidden = pose_features(0.0, np.nan)
    assert exact_stroke("volley", hidden, ball=0.3) == ("forehand_volley", "ball")
    assert exact_stroke("volley", hidden) == ("backhand_volley", "hidden")
    assert exact_stroke("overhead", hidden) == ("bandeja", "hidden")


def test_a_lob_and_a_serve_have_no_side():
    assert exact_stroke("lob", pose_features(0.0, -0.2)) == ("lob", "none")
    assert exact_stroke("serve", pose_features(0.0, 0.2)) == ("serve", "none")


def highest(value: float) -> np.ndarray:
    features = np.full(len(FEATURE_NAMES), np.nan)
    features[FEATURE_NAMES.index("wrist_highest")] = value
    return features


def test_a_wrist_that_never_reached_the_shoulder_is_not_an_overhead():
    classes = np.array(["lob", "overhead", "volley"])
    likely = np.array([0.3, 0.45, 0.25])
    assert pick_group(classes, likely, highest(-0.3)) == ("lob", 0.3)
    assert pick_group(classes, likely, highest(0.2)) == ("overhead", 0.45)
    assert pick_group(classes, likely, highest(np.nan)) == ("overhead", 0.45)


def test_a_wrist_blurred_out_at_contact_is_read_a_frame_off():
    def player(wrist_seen: bool) -> PoseFrame:
        points = np.full((17, 2), 500.0, np.float32)
        points[0] = (500, 400)  # nose
        points[5], points[6] = (470, 450), (530, 450)  # shoulders
        points[11], points[12] = (480, 600), (520, 600)  # hips
        points[10] = (620, 520)  # right wrist, out to the right
        scores = np.ones(17)
        scores[10] = 1.0 if wrist_seen else 0.2
        return PoseFrame(np.array([450.0, 380, 550, 780]), points, scores)

    poses = {f: player(wrist_seen=f != HIT) for f in range(HIT - 20, HIT + 10)}
    inputs = hit_inputs(poses, HIT, FPS, HEIGHT)
    assert inputs[FEATURE_NAMES.index("wrist_side")] == pytest.approx(0.3)
    assert exact_stroke("volley", inputs) == ("forehand_volley", "racket")


def test_a_wrist_well_under_the_head_at_contact_is_not_an_overhead():
    classes = np.array(["lob", "overhead"])
    low = highest(0.2)  # the follow-through went high, the contact was low
    low[FEATURE_NAMES.index("wrist_over_head")] = -0.5
    assert pick_group(classes, np.array([0.4, 0.6]), low) == ("lob", 0.4)


def test_a_ball_that_climbs_high_after_the_hit_makes_it_a_lob():
    classes = np.array(["ground_stroke", "lob", "overhead"])
    inputs = np.full(len(INPUT_NAMES), np.nan)
    inputs[INPUT_NAMES.index("ball_rise")] = 0.6
    assert pick_group(classes, np.array([0.5, 0.2, 0.3]), inputs) == ("lob", 0.5)
    assert pick_group(classes, np.array([0.2, 0.2, 0.6]), inputs)[0] == "overhead"
    inputs[INPUT_NAMES.index("ball_rise")] = 0.2
    assert pick_group(classes, np.array([0.5, 0.2, 0.3]), inputs)[0] == "ground_stroke"


def test_a_wrist_in_front_of_the_body_is_a_backhand():
    assert exact_stroke("volley", pose_features(0.0, 0.05))[0] == "backhand_volley"
    assert exact_stroke("volley", pose_features(0.0, 0.2))[0] == "forehand_volley"


def test_the_ball_past_the_net_before_the_hit_is_counted_in_seconds():
    ball = {f: (500.0, 300.0 if f < 40 else 700.0) for f in range(10, HIT)}
    features = named(ball_features(ball, HIT, FPS, HEIGHT, net_y=500.0))
    assert features["ball_far_seconds"] == pytest.approx(1.0)
    assert np.isnan(named(ball_features(ball, HIT, FPS, HEIGHT))["ball_far_seconds"])


def test_the_first_hit_of_a_point_is_a_serve_and_a_hit_in_a_rally_is_not():
    classes = np.array(["ground_stroke", "overhead", "serve"])
    inputs = np.full(len(INPUT_NAMES), np.nan)
    inputs[INPUT_NAMES.index("wrist_over_head")] = -0.3
    inputs[INPUT_NAMES.index("ball_far_seconds")] = 0.0
    assert pick_group(classes, np.array([0.6, 0.1, 0.3]), inputs) == ("serve", 0.6)
    inputs[INPUT_NAMES.index("ball_far_seconds")] = 2.0
    assert pick_group(classes, np.array([0.3, 0.1, 0.6]), inputs)[0] == "ground_stroke"


def test_an_overhead_with_no_rally_before_it_is_not_a_serve():
    classes = np.array(["overhead", "serve"])
    inputs = np.full(len(INPUT_NAMES), np.nan)
    inputs[INPUT_NAMES.index("wrist_over_head")] = 0.1
    inputs[INPUT_NAMES.index("ball_far_seconds")] = 0.0
    assert pick_group(classes, np.array([0.7, 0.3]), inputs)[0] == "overhead"


def test_a_bounce_just_before_the_hit_rules_out_a_volley_and_a_serve():
    classes = np.array(["ground_stroke", "serve", "volley"])
    inputs = np.full(len(INPUT_NAMES), np.nan)
    likely = np.array([0.2, 0.3, 0.5])
    assert pick_group(classes, likely, inputs)[0] == "volley"
    assert pick_group(classes, likely, inputs, bounce=0.5) == ("ground_stroke", 0.2)
    assert pick_group(classes, likely, inputs, bounce=2.5)[0] == "volley"


def test_the_last_bounce_before_a_hit_is_timed_and_the_hit_itself_left_out():
    assert bounce_seconds([40, 70, 130], HIT, FPS) == pytest.approx(1.0)
    assert np.isnan(bounce_seconds([98, 130], HIT, FPS))  # the hit, read as a bounce
    assert np.isnan(bounce_seconds([], HIT, FPS))
