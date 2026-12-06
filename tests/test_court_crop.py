import numpy as np

from courtvision.detectors.court_crop import court_crop
from courtvision.evaluation.court import court_estimate

# Service-line ends of a court seen from behind, 1920 x 1080.
COURT = court_estimate([[700, 600], [1200, 600], [1500, 850], [400, 850]])
SIZE = (1920, 1080)


def test_our_court_is_kept_and_the_courts_beside_it_are_black():
    crop = court_crop(COURT, SIZE)
    frame = np.full((1080, 1920, 3), 200, np.uint8)
    kept = crop.apply(frame)
    x0, y0 = crop.box[:2]

    def pixel(x, y):
        return kept[y - y0, x - x0, 0]

    assert pixel(950, 700) == 200  # on our court
    assert pixel(950, 1070) == 200  # the near floor, down to the picture's edge
    assert pixel(950, 400) == 200  # in the air above the far glass
    assert pixel(100, 30) == 200  # a lob, high in the picture
    assert pixel(60, 450) == 0  # beside the far end: the next court


def test_a_ball_in_the_crop_comes_back_in_picture_pixels():
    crop = court_crop(COURT, SIZE)
    x0, y0 = crop.box[:2]
    assert crop.to_image(10.0, 20.0) == (x0 + 10.0, y0 + 20.0)


def test_the_crop_keeps_the_trackers_16_by_9():
    x0, y0, x1, y1 = court_crop(COURT, SIZE).box
    assert abs((x1 - x0) / (y1 - y0) - 16 / 9) < 0.01


def test_a_lob_above_the_court_is_kept_anywhere_across_the_top():
    crop = court_crop(COURT, SIZE)
    assert crop.contains(100.0, 20.0)
    assert crop.contains(1800.0, 20.0)
    assert not crop.contains(60.0, 450.0)  # still black beside the far end


def test_an_upright_video_gets_black_bars_not_a_squashed_picture():
    upright = court_estimate([[300, 1000], [780, 1000], [1000, 1400], [80, 1400]])
    crop = court_crop(upright, (1080, 1920))
    x0, y0, x1, y1 = crop.box
    assert abs((x1 - x0) / (y1 - y0) - 16 / 9) < 0.01
    kept = crop.apply(np.full((1920, 1080, 3), 200, np.uint8))
    assert kept.shape[:2] == (y1 - y0, x1 - x0)
    assert kept[(y1 - y0) // 2, 0, 0] == 0  # a black bar at the left edge
    assert crop.to_image(-x0 + 10.0, 0.0)[0] == 10.0  # bars don't shift the ball
