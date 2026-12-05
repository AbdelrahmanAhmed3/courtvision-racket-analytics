"""Committed hand labels must pass the checks, so CI rejects a broken labels file."""

from pathlib import Path

import pytest

from courtvision.evaluation.ball_labels import (
    find_ball_problems,
    is_ball_labels_path,
    load_ball_labels,
)
from courtvision.evaluation.checks import find_all_problems
from courtvision.evaluation.labels import load_labels

LABELS_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "labels"
ALL_FILES = sorted(LABELS_DIR.glob("*.json"))
LABEL_FILES = [path for path in ALL_FILES if not is_ball_labels_path(path)]
BALL_FILES = [path for path in ALL_FILES if is_ball_labels_path(path)]


@pytest.mark.parametrize("path", LABEL_FILES, ids=lambda path: path.stem)
def test_committed_labels_pass_the_checks(path: Path) -> None:
    assert find_all_problems(load_labels(path)) == []


@pytest.mark.parametrize("path", BALL_FILES, ids=lambda path: path.stem)
def test_committed_ball_labels_pass_the_checks(path: Path) -> None:
    clip = path.with_name(path.name.replace("--ball.json", ".json"))
    assert find_ball_problems(load_ball_labels(path), load_labels(clip)) == []
