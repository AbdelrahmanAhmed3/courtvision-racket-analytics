import pytest

from courtvision.evaluation.ball_labels import (
    HIDDEN,
    OUT,
    SEEN,
    BallLabels,
    BallMark,
    ball_labels_path,
    find_ball_problems,
    load_ball_labels,
    save_ball_labels,
)
from courtvision.evaluation.ball_session import BallSession
from courtvision.evaluation.labels import Segment, VideoLabels


def clip() -> VideoLabels:
    """Two labelled rallies, frames 10-14 and 30-32, and a skipped segment."""

    def segment(start, end, status, rally=None):
        return Segment(
            start=start,
            end=end,
            status=status,
            rally_start=rally[0] if rally else None,
            rally_end=rally[1] if rally else None,
            events=[],
            boxes={},
            reviewed_box_frames=[],
        )

    return VideoLabels(
        video="clip.mov",
        source_url="",
        fps=30.0,
        width=1920,
        height=1080,
        frame_count=60,
        box_interval=None,
        segments=[
            segment(0, 20, "label", (10, 14)),
            segment(20, 25, "skip"),
            segment(25, 60, "label", (30, 32)),
        ],
    )


def session(**suggested) -> BallSession:
    suggestions = {int(f[1:]): xy for f, xy in suggested.items()}
    return BallSession(clip(), BallLabels("clip.mov"), suggestions)


def test_the_ball_file_sits_next_to_the_clips_labels():
    assert ball_labels_path("evaluation/labels/IMG_1089.json").name == (
        "IMG_1089--ball.json"
    )


def test_ball_labels_save_and_load_back(tmp_path):
    ball = BallLabels("clip.mov")
    ball.mark(0, BallMark(10, SEEN, 500.25, 300.0))
    ball.mark(0, BallMark(11, HIDDEN))
    ball.mark(25, BallMark(30, OUT))
    path = tmp_path / "clip--ball.json"
    save_ball_labels(ball, path)

    loaded = load_ball_labels(path)
    assert loaded.get(0, 10) == BallMark(10, SEEN, 500.2, 300.0)  # 0.1 px is enough
    assert loaded.get(0, 11).state == HIDDEN
    assert loaded.get(25, 30).state == OUT


def test_only_a_seen_ball_has_a_position():
    with pytest.raises(ValueError):
        BallMark(10, HIDDEN, 5.0, 5.0)
    with pytest.raises(ValueError):
        BallMark(10, SEEN)


def test_the_checks_catch_frames_outside_rallies_and_the_picture():
    ball = BallLabels("clip.mov")
    ball.mark(0, BallMark(15, HIDDEN))  # the rally ends at 14
    ball.mark(0, BallMark(12, SEEN, 2000.0, 10.0))  # wider than the picture
    ball.mark(20, BallMark(22, OUT))  # a skipped segment
    assert len(find_ball_problems(ball, clip())) == 3


def test_space_keeps_the_suggestion_and_moves_on():
    labelling = session(f10=(100.0, 200.0))
    assert labelling.frame == 10  # opens at the first unlabelled rally frame
    labelling.key("space")
    assert labelling.ball.get(0, 10) == BallMark(10, SEEN, 100.0, 200.0)
    assert labelling.frame == 11


def test_without_a_suggestion_space_asks_for_a_click():
    labelling = session()
    labelling.key("space")
    assert labelling.ball.get(0, 10) is None
    assert labelling.frame == 10
    assert "click" in labelling.message


def test_a_click_puts_the_ball_there_and_moves_on():
    labelling = session(f10=(100.0, 200.0))
    labelling.click(640.0, 360.0)
    assert labelling.ball.get(0, 10) == BallMark(10, SEEN, 640.0, 360.0)
    assert labelling.frame == 11


def test_hidden_and_out_move_on_and_the_rally_end_leads_to_the_next_rally():
    labelling = session()
    for key in ("h", "h", "o", "h", "h"):  # frames 10 to 14
        labelling.key(key)
    assert labelling.ball.get(0, 12).state == OUT
    assert (labelling.rally, labelling.frame) == (25, 30)


def test_n_finds_the_next_unlabelled_frame_and_wraps_round():
    labelling = session()
    labelling.key("h")  # frame 10
    labelling.go_to(32)
    labelling.key("n")
    assert labelling.frame == 11  # back round to the first rally, past the done 10


def test_the_tool_opens_where_labelling_stopped():
    ball = BallLabels("clip.mov")
    for frame in (10, 11):
        ball.mark(0, BallMark(frame, HIDDEN))
    assert BallSession(clip(), ball, {}).frame == 12


def test_stepping_stays_inside_the_rally():
    labelling = session()
    labelling.key("f")
    assert labelling.frame == 14
    labelling.key("s")
    assert labelling.frame == 10


def test_x_deletes_this_frames_label():
    labelling = session()
    labelling.key("h")
    labelling.key("a")
    labelling.key("x")
    assert labelling.ball.get(0, 10) is None
    assert labelling.dirty
