from courtvision.analytics.ball_on_feet import drop_ball_on_feet
from courtvision.detectors.base import Detection
from courtvision.detectors.tracknet_adapter import BallPoint

FPS = 30.0


def players(frames, shift=0.0):
    """One player, box 100 wide and 200 high, moving right by shift a frame."""
    return {
        f: [
            (
                7,
                Detection(
                    f, "person", 1.0, 300 + shift * f, 300, 400 + shift * f, 500, ""
                ),
            )
        ]
        for f in frames
    }


def seen(ball):
    return [p.frame for p in ball if p.x is not None]


def test_a_ball_that_stays_on_a_players_feet_is_a_shoe():
    ball = [BallPoint(f, 350, 490, 1.0) for f in range(10)]
    assert seen(drop_ball_on_feet(ball, players(range(10)), FPS)) == []


def test_a_shoe_is_dropped_while_the_player_walks():
    ball = [BallPoint(f, 350 + 5 * f, 490, 1.0) for f in range(10)]
    assert seen(drop_ball_on_feet(ball, players(range(10), shift=5), FPS)) == []


def test_a_ball_that_crosses_the_feet_in_two_frames_is_kept():
    ball = [BallPoint(f, 200 + 60 * f, 490, 1.0) for f in range(6)]  # on at 2 and 3
    assert seen(drop_ball_on_feet(ball, players(range(6)), FPS)) == list(range(6))


def test_a_ball_at_the_players_chest_is_kept():
    ball = [BallPoint(f, 350, 380, 1.0) for f in range(10)]
    assert seen(drop_ball_on_feet(ball, players(range(10)), FPS)) == list(range(10))


def test_only_the_stay_is_dropped_not_the_flight_before_it():
    ball = [BallPoint(f, 350, 100 + 40 * f, 1.0) for f in range(5)]  # falling
    ball += [BallPoint(f, 350, 490, 1.0) for f in range(5, 12)]  # then on the feet
    assert seen(drop_ball_on_feet(ball, players(range(12)), FPS)) == list(range(5))


def test_a_missed_frame_does_not_end_the_stay():
    ball = [BallPoint(f, 350, 490, 1.0) for f in (0, 1, 3, 4)]
    ball.insert(2, BallPoint(2, None, None, 0.0))
    assert seen(drop_ball_on_feet(ball, players(range(5)), FPS)) == []
