"""What the keys and clicks of the ball labelling tool do (scripts/label_ball.py).

Kept apart from the window so it can be tested. The tool steps through the
frames of each labelled rally; on each, the tracker's suggestion is shown and
one key accepts it, a click puts the ball elsewhere, or a key says it is hidden
or out of the picture. Each of these moves on to the next frame.
"""

from __future__ import annotations

from collections.abc import Mapping

from courtvision.evaluation.ball_labels import (
    HIDDEN,
    OUT,
    SEEN,
    BallLabels,
    BallMark,
    progress,
    rally_frames,
)
from courtvision.evaluation.labels import VideoLabels

KEY_HELP = (
    ("space", "the suggestion is right: keep it, next frame"),
    ("click", "the ball is here (on the picture or the zoom), next"),
    ("h", "hidden: in the picture, but can't be seen"),
    ("o", "out of the picture (above the top, beyond a side)"),
    ("a / d", "previous / next frame"),
    ("s / f", "10 frames back / forward"),
    ("n", "next frame without a label"),
    (", / .", "previous / next rally"),
    ("x", "delete this frame's label"),
    ("q", "save and quit"),
)


class BallSession:
    def __init__(
        self,
        labels: VideoLabels,
        ball: BallLabels,
        suggestions: Mapping[int, tuple[float, float]],
        frame: int | None = None,
    ) -> None:
        self.labels, self.ball, self.suggestions = labels, ball, suggestions
        self.rallies = list(rally_frames(labels).items())
        if not self.rallies:
            raise ValueError("No labelled rallies: mark rally starts and ends first")
        self.rally_index = 0
        self.frame = self.rallies[0][1].start
        self.dirty = False
        self.message = ""
        if frame is not None:
            self.go_to(frame)
        elif self.current() is not None:  # open at the first unlabelled frame
            self._next_unlabelled()

    @property
    def rally(self) -> int:
        return self.rallies[self.rally_index][0]

    @property
    def frames(self) -> range:
        return self.rallies[self.rally_index][1]

    def current(self) -> BallMark | None:
        return self.ball.get(self.rally, self.frame)

    def suggestion(self) -> tuple[float, float] | None:
        return self.suggestions.get(self.frame)

    def progress(self) -> tuple[int, int]:
        return progress(self.ball, self.labels)

    def go_to(self, frame: int) -> None:
        """Go to a frame; one outside every rally goes to the nearest rally frame."""
        for index, (_, frames) in enumerate(self.rallies):
            if frame in frames:
                self.rally_index, self.frame = index, frame
                return
        self.frame = min(max(frame, self.frames.start), self.frames[-1])

    def key(self, key: str) -> None:
        self.message = ""
        actions = {
            "space": self._accept,
            "h": lambda: self._set(BallMark(self.frame, HIDDEN)),
            "o": lambda: self._set(BallMark(self.frame, OUT)),
            "a": lambda: self._step(-1),
            "d": lambda: self._step(1),
            "s": lambda: self._step(-10),
            "f": lambda: self._step(10),
            "n": self._next_unlabelled,
            ",": lambda: self._to_rally(self.rally_index - 1),
            ".": lambda: self._to_rally(self.rally_index + 1),
            "x": self._delete,
        }
        if key in actions:
            actions[key]()

    def click(self, x: float, y: float) -> None:
        self.message = ""
        if 0 <= x < self.labels.width and 0 <= y < self.labels.height:
            self._set(BallMark(self.frame, SEEN, x, y))

    def _accept(self) -> None:
        suggestion = self.suggestion()
        if suggestion is None:
            self.message = "No suggestion here: click the ball, or h / o"
            return
        self._set(BallMark(self.frame, SEEN, *suggestion))

    def _set(self, mark: BallMark) -> None:
        self.ball.mark(self.rally, mark)
        self.dirty = True
        self._advance()

    def _delete(self) -> None:
        marks = self.ball.rallies.get(self.rally, {})
        if marks.pop(self.frame, None) is not None:
            self.dirty = True

    def _advance(self) -> None:
        """The next frame of the rally, or the next rally's first unlabelled one."""
        if self.frame + 1 in self.frames:
            self.frame += 1
        elif self.rally_index + 1 < len(self.rallies):
            self.message = "Rally done: on to the next one"
            self._to_rally(self.rally_index + 1)
        else:
            self.message = "Last frame of the last rally"

    def _step(self, frames: int) -> None:
        self.frame = min(max(self.frame + frames, self.frames.start), self.frames[-1])

    def _to_rally(self, index: int) -> None:
        if 0 <= index < len(self.rallies):
            self.rally_index = index
            rally, frames = self.rallies[index]
            marks = self.ball.rallies.get(rally, {})
            self.frame = next((f for f in frames if f not in marks), frames.start)

    def _next_unlabelled(self) -> None:
        """The first unlabelled frame after this one, wrapping round to the start."""
        order = [(r, f) for r, frames in self.rallies for f in frames]
        here = order.index((self.rally, self.frame))
        for rally, frame in order[here + 1 :] + order[: here + 1]:
            if self.ball.get(rally, frame) is None:
                self.go_to(frame)
                return
        self.message = "Every rally frame has a ball label"
