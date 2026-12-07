from courtvision.analytics.hidden_hits import hidden_ball_hits
from courtvision.detectors.base import Detection
from courtvision.detectors.tracknet_adapter import BallPoint

FPS = 30.0


def path(points):
    """Ball points from (frame, x, y), None x where hidden."""
    return [BallPoint(f, x, y, 0.0 if x is None else 1.0) for f, x, y in points]


def box(frame, x1, y1, x2, y2):
    return Detection(frame, "person", 1.0, x1, y1, x2, y2, "")


def flying_back(gap_start=10, gap=4):
    """Right into a player's box, hidden for gap frames, then back left."""
    points = [
        (f, 300 + 20 * (f - gap_start), 400)
        for f in range(gap_start - 4, gap_start + 1)
    ]
    points += [(f, None, None) for f in range(gap_start + 1, gap_start + 1 + gap)]
    back = gap_start + 1 + gap
    points += [(f, 300 - 20 * (f - back), 380) for f in range(back, back + 5)]
    return path(points)


def players(frames, track_id=7, x1=290, x2=360):
    return {f: [(track_id, box(f, x1, 300, x2, 500))] for f in frames}


def test_a_ball_hidden_near_a_swinging_player_who_sends_it_back_is_a_hit():
    hits = hidden_ball_hits(flying_back(), players(range(30)), [(12, 7)], FPS)
    assert hits == [(12, 7)]  # hidden on 11 to 14: the middle of 10 and 15


def test_a_swing_long_after_the_ball_came_back_does_not_count():
    assert hidden_ball_hits(flying_back(), players(range(30)), [(30, 7)], FPS) == []


def test_no_swing_from_that_player_is_no_hit():
    swings = [(12, 3)]  # someone else swung
    assert hidden_ball_hits(flying_back(), players(range(30)), swings, FPS) == []


def test_a_ball_hidden_too_long_is_not_one_hit():
    ball = flying_back(gap=20)  # two thirds of a second
    assert hidden_ball_hits(ball, players(range(40)), [(20, 7)], FPS) == []


def test_a_ball_that_keeps_its_direction_was_not_hit():
    points = [(f, 300 + 20 * (f - 10), 400) for f in range(6, 11)]
    points += [(f, None, None) for f in range(11, 15)]
    points += [(f, 300 + 20 * (f - 10), 400) for f in range(15, 20)]
    assert hidden_ball_hits(path(points), players(range(30)), [(12, 7)], FPS) == []


def test_a_player_far_from_where_the_ball_vanished_is_not_the_hitter():
    far = players(range(30), x1=1000, x2=1070)  # 640 px away, box 200 high
    assert hidden_ball_hits(flying_back(), far, [(12, 7)], FPS) == []


def test_a_wider_turn_is_needed_when_asked():
    # Deflected upward, 27 degrees off its path.
    points = [(f, 300 + 20 * (f - 10), 400) for f in range(6, 11)]
    points += [(f, None, None) for f in range(11, 15)]
    points += [(f, 300 + 20 * (f - 15), 400 - 10 * (f - 15)) for f in range(15, 20)]
    ball = path(points)
    assert hidden_ball_hits(
        ball, players(range(30)), [(12, 7)], FPS, min_turn_degrees=20
    )
    assert not hidden_ball_hits(
        ball, players(range(30)), [(12, 7)], FPS, min_turn_degrees=30
    )
