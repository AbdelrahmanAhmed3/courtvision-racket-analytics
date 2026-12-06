"""Show the ball tracker only our court: the rest of the picture blacked out.

From a phone on the back glass the next courts are in the picture, and their
balls are found too. The court's floor (from the clicked court points), with a
margin around it and raised for balls in the air, is kept, and so is the whole
band across the top of the picture above it, where lobs fly; the rest (the
next courts, beside ours) is black,
and the picture is cropped to the kept part at the tracker's 16:9, so the ball
is also bigger in the tracker's small input. A part too tall for 16:9, as in an
upright (portrait) video, gets black bars beside it rather than being squashed.

Court template units: x across the court (10 m), y along it (20 m), both 0 to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from courtvision.calibration.homography import (
    HomographyEstimate,
    project_template_points,
)

COURT_WIDTH_M, COURT_LENGTH_M = 10.0, 20.0


@dataclass(frozen=True)
class CourtCrop:
    polygon: np.ndarray  # image pixels: the court, raised, down to the bottom
    top: float  # and everything above this row is kept too
    # x0, y0, x1, y1 of the crop in the image; past its edges for black bars
    box: tuple[int, int, int, int]

    def contains(self, x: float, y: float) -> bool:
        inside = cv2.pointPolygonTest(self.polygon.astype(np.float32), (x, y), False)
        return y <= self.top or inside >= 0

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """The frame with everything outside the kept part black, cropped."""
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [self.polygon.astype(np.int32)], 255)
        mask[: int(self.top) + 1] = 255
        kept = cv2.bitwise_and(frame, frame, mask=mask)
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = self.box
        inside = kept[max(y0, 0) : min(y1, height), max(x0, 0) : min(x1, width)]
        return cv2.copyMakeBorder(
            inside,
            max(-y0, 0),
            max(y1 - height, 0),
            max(-x0, 0),
            max(x1 - width, 0),
            cv2.BORDER_CONSTANT,
            value=0,
        )

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        """A point in the cropped frame back in the full picture."""
        return x + self.box[0], y + self.box[1]


def court_crop(
    estimate: HomographyEstimate,
    image_size: tuple[int, int],
    margin_m: float = 2.0,
    height_m: float = 8.0,
    near_y: float = 0.8,
    aspect: float = 16 / 9,
) -> CourtCrop:
    """The court's floor with margin_m around it, raised height_m for the air.

    Raising uses the court's width in pixels at the far corners as the scale
    upward too, a fair guess for a camera that is not tilted much. A phone on
    the back glass stands about on the near baseline, so the near part of the
    court projects wildly (to infinity at the baseline): the floor is taken up
    to near_y along the court, and the kept part runs from there straight down
    to the bottom of the picture.
    """
    width, height = image_size
    sx, sy = margin_m / COURT_WIDTH_M, margin_m / COURT_LENGTH_M
    floor = np.float32([[-sx, -sy], [1 + sx, -sy], [1 + sx, near_y], [-sx, near_y]])
    corners = project_template_points(floor, estimate)
    far = corners[:2]
    one_metre = project_template_points(floor[:2] + [1 / COURT_WIDTH_M, 0], estimate)
    metres = np.linalg.norm(one_metre - far, axis=1)
    raised = far - np.stack([np.zeros(2), metres * height_m], axis=1)
    near = corners[2:]
    bottom = np.stack([near[:, 0], np.full(2, height)], axis=1)
    points = np.vstack([corners, raised, bottom]).astype(np.float32)
    points[:, 0] = points[:, 0].clip(0, width - 1)
    points[:, 1] = points[:, 1].clip(0, height - 1)
    polygon = cv2.convexHull(points).reshape(-1, 2)
    # Lobs climb higher in the picture than the raised far corners, most near
    # the net and the near half, where the court is bigger in the picture: on
    # IMG_1089, 17 % of the hand-labelled ball was above the raised court.
    top = float(polygon[:, 1].min())
    kept = np.vstack([polygon, [[0, 0], [width - 1, 0]]])
    return CourtCrop(polygon, top, _box(kept, width, height, aspect))


def _box(polygon, width: int, height: int, aspect: float):
    """The polygon's bounding box, widened or heightened to aspect.

    Kept inside the image where it fits; where it can't (wider than an upright
    picture), it is centred on the image and reaches past its edges.
    """
    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0)
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect

    def place(centre, size, limit):
        if size > limit:
            return (limit - size) / 2
        return min(max(centre - size / 2, 0), limit - size)

    left = int(round(place((x0 + x1) / 2, w, width)))
    top = int(round(place((y0 + y1) / 2, h, height)))
    return left, top, left + int(round(w)), top + int(round(h))
