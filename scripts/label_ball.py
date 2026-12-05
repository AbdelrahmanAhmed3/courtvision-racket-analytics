"""Label the ball on every frame of a clip's labelled rallies (#77).

Example (after label_clip.py has marked the rallies and the court, and
compare_ball_trackers.py --court-crop has cached the tracker's ball):
    python scripts/label_ball.py --input ~/Downloads/IMG_1089.MOV

On each frame the tracker's ball is suggested (yellow ring): space keeps it, a
click puts the ball elsewhere (on the picture, or more exactly on the zoom in
the side panel), h says it is hidden and o out of the picture. Each moves on to
the next frame. Labels autosave after every change to
evaluation/labels/<clip>--ball.json, next to the clip's labels, which this tool
never changes. See docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from label_clip import FrameReader  # noqa: E402

from courtvision.evaluation.ball_labels import (  # noqa: E402
    SEEN,
    BallLabels,
    ball_labels_path,
    load_ball_labels,
    save_ball_labels,
)
from courtvision.evaluation.ball_session import KEY_HELP, BallSession  # noqa: E402
from courtvision.evaluation.labels import load_labels  # noqa: E402

WINDOW = "CourtVision ball labelling"
PANEL_WIDTH = 400
ZOOM = 3
ZOOM_SIZE = (360, 204)  # in the panel; shows 120 x 68 picture pixels
ZOOM_TOP = 96
TRAIL = 8  # earlier seen frames drawn as small dots
KEY_CODES = {27: "esc", 32: "space"}
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
SUGGESTION_COLOUR = (0, 220, 255)
LABEL_COLOUR = (60, 230, 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="The labelled clip.")
    parser.add_argument("--labels", help="Its labels (default: evaluation/labels/).")
    parser.add_argument(
        "--suggestions",
        default="wasb-crop",
        help="Ball cache to suggest from, outputs/predictions/<clip>--tracks-<this>"
        ".json (default: wasb-crop, the tracker on our court only).",
    )
    parser.add_argument("--max-width", type=int, default=1400, help="Window width.")
    parser.add_argument("--max-height", type=int, default=900)
    parser.add_argument("--frame", type=int, help="Frame to open at.")
    return parser.parse_args()


def load_suggestions(stem: str, size: str) -> dict[int, tuple[float, float]]:
    path = PREDICTIONS_DIR / f"{stem}--tracks-{size}.json"
    if not path.exists():
        print(f"No suggestions ({path} not found): every ball is clicked")
        return {}
    segments = json.loads(path.read_text())["segments"].values()
    return {
        f: (x, y)
        for segment in segments
        for f, x, y in segment["ball"]
        if x is not None
    }


class Zoom:
    """The magnified patch in the side panel, and where it is in the picture."""

    def __init__(self, picture_size: tuple[int, int]) -> None:
        self.picture_size = picture_size
        self.left = self.top = 0

    def centre_on(self, x: float, y: float) -> None:
        width, height = ZOOM_SIZE[0] // ZOOM, ZOOM_SIZE[1] // ZOOM
        self.left = int(min(max(x - width / 2, 0), self.picture_size[0] - width))
        self.top = int(min(max(y - height / 2, 0), self.picture_size[1] - height))

    def patch(self, frame: np.ndarray) -> np.ndarray:
        width, height = ZOOM_SIZE[0] // ZOOM, ZOOM_SIZE[1] // ZOOM
        patch = frame[self.top : self.top + height, self.left : self.left + width]
        return cv2.resize(patch, ZOOM_SIZE, interpolation=cv2.INTER_NEAREST)

    def to_panel(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.left) * ZOOM), int((y - self.top) * ZOOM)

    def to_picture(self, x: float, y: float) -> tuple[float, float]:
        return self.left + x / ZOOM, self.top + y / ZOOM


def zoom_centre(session: BallSession) -> tuple[float, float]:
    """The label, the suggestion, the last seen ball, or the picture's centre."""
    mark = session.current()
    if mark is not None and mark.state == SEEN:
        return mark.x, mark.y
    if session.suggestion() is not None:
        return session.suggestion()
    for frame in range(session.frame - 1, session.frames.start - 1, -1):
        earlier = session.ball.get(session.rally, frame)
        if earlier is not None and earlier.state == SEEN:
            return earlier.x, earlier.y
    return session.labels.width / 2, session.labels.height / 2


def render(session: BallSession, frame: np.ndarray, scale: float, zoom: Zoom):
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    zoom.centre_on(*zoom_centre(session))
    patch = zoom.patch(frame)

    def ring(image, centre, colour, radius, thickness):
        cv2.circle(image, centre, radius, colour, thickness, cv2.LINE_AA)

    for back in range(TRAIL, 0, -1):
        earlier = session.ball.get(session.rally, session.frame - back)
        if earlier is not None and earlier.state == SEEN:
            ring(
                view,
                (int(earlier.x * scale), int(earlier.y * scale)),
                LABEL_COLOUR,
                2,
                -1,
            )
    suggestion = session.suggestion()
    if suggestion is not None:
        ring(
            view,
            (int(suggestion[0] * scale), int(suggestion[1] * scale)),
            SUGGESTION_COLOUR,
            10,
            1,
        )
        ring(patch, zoom.to_panel(*suggestion), SUGGESTION_COLOUR, 14, 1)
    mark = session.current()
    if mark is not None and mark.state == SEEN:
        ring(view, (int(mark.x * scale), int(mark.y * scale)), LABEL_COLOUR, 4, -1)
        ring(patch, zoom.to_panel(mark.x, mark.y), LABEL_COLOUR, 3, -1)
    elif mark is not None:
        cv2.putText(view, mark.state.upper(), (12, 36), 0, 1.0, LABEL_COLOUR, 2)

    panel = np.full((max(view.shape[0], 640), PANEL_WIDTH, 3), 30, np.uint8)
    rally_number = session.rally_index + 1
    position = session.frame - session.frames.start + 1
    done, total = session.progress()
    y = _text(
        panel,
        f"Rally {rally_number}/{len(session.rallies)}, frame {session.frame}",
        26,
        0.6,
    )
    y = _text(panel, f"{position} of {len(session.frames)} in this rally", y, 0.45)
    y = _text(
        panel,
        f"Labelled: {done} of {total} rally frames ({done / total:.0%})",
        y,
        0.45,
        (120, 220, 120),
    )
    panel[ZOOM_TOP : ZOOM_TOP + ZOOM_SIZE[1], 12 : 12 + ZOOM_SIZE[0]] = patch
    y = ZOOM_TOP + ZOOM_SIZE[1] + 22
    for line in textwrap.wrap(session.message, 44):
        y = _text(panel, line, y, 0.45, (0, 220, 255))
    y += 6
    for key, meaning in KEY_HELP:
        y = _text(panel, f"{key:>6}  {meaning}", y, 0.38, (170, 170, 170))
    view = cv2.copyMakeBorder(
        view,
        0,
        panel.shape[0] - view.shape[0],
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30),
    )
    return np.hstack([view, panel])


def _text(panel, text, y, size, colour=(235, 235, 235)) -> int:
    cv2.putText(panel, text, (12, y), 0, size, colour, 1, cv2.LINE_AA)
    return y + int(32 * size + 5)


def main() -> None:
    args = parse_args()
    stem = Path(args.input).stem
    labels_path = Path(
        args.labels or REPO_ROOT / "evaluation" / "labels" / f"{stem}.json"
    )
    labels = load_labels(labels_path)
    ball_path = ball_labels_path(labels_path)
    ball = (
        load_ball_labels(ball_path) if ball_path.exists() else BallLabels(labels.video)
    )
    print(f"Ball labels: {ball_path}")

    session = BallSession(
        labels, ball, load_suggestions(stem, args.suggestions), args.frame
    )
    reader = FrameReader(args.input)
    scale = min(
        1.0,
        (args.max_width - PANEL_WIDTH) / labels.width,
        args.max_height / labels.height,
    )
    zoom = Zoom((labels.width, labels.height))
    clicks = []

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONUP:
            return
        view_width = int(labels.width * scale)
        if x < view_width and y < labels.height * scale:
            clicks.append((x / scale, y / scale))
        inside_zoom = (
            0 <= x - view_width - 12 < ZOOM_SIZE[0] and 0 <= y - ZOOM_TOP < ZOOM_SIZE[1]
        )
        if inside_zoom:
            clicks.append(zoom.to_picture(x - view_width - 12, y - ZOOM_TOP))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        for point in clicks:
            session.click(*point)
        clicks.clear()
        if session.dirty:
            save_ball_labels(session.ball, ball_path)
            session.dirty = False
        frame = reader.read(session.frame)
        cv2.imshow(WINDOW, render(session, frame, scale, zoom))
        code = cv2.waitKeyEx(30)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if code == -1:
            continue
        key = KEY_CODES.get(code, chr(code).lower() if 0 <= code < 128 else "")
        if key == "q":
            break
        session.key(key)
    save_ball_labels(session.ball, ball_path)
    cv2.destroyAllWindows()
    print(f"Saved {ball_path}")


if __name__ == "__main__":
    main()
