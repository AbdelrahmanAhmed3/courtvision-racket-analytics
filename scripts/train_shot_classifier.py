"""Train and score a shot-type classifier on the near players' labelled hits (#62).

Each labelled near-team impact (P1 and P2) with a stroke, other than "unsure",
becomes one example: the hitter's pose features around the hit
(analytics.shot_types). The hitter's pose comes from the pose cache
(try_pose.py): the near players' boxes are linked over time with the IoU
tracker, and the boxes at the rally start say who is who. Where the tracker lost
the labelled player, the near player on their side of the picture is used
(P1 on the left, P2 on the right, as numbered at the rally start).

Models are scored with whole rallies held out (5 folds), for the detailed stroke
and for its group, against two baselines: always the most common class, and
"hitting wrist above the head is an overhead". Then each is trained on every
example and saved for the demo.

With --ball, the ball's path around the hit is added (#117) and the stroke is
named in two steps: a model picks the group from the pose and the ball, then a
player's rules name the stroke inside it (shot_types.exact_stroke). Each naming
is scored as right, close (same group) or bad (another group, or the wrong side
of the body). --test scores models trained on --labels on other labels files.

Example:
    python scripts/train_shot_classifier.py --labels evaluation/labels/IMG_10*.json
    python scripts/train_shot_classifier.py --labels evaluation/labels/IMG_10*.json \
        --ball wasb_padel_3clips-crop --test evaluation/labels/IMG_1100.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from try_swing_hits import (  # noqa: E402
    POSE_DIR,
    PREDICTIONS_DIR,
    load_pose,
    near_player_tracks,
)

from courtvision.analytics.shot_types import (  # noqa: E402
    BACKHAND_SIDE,
    FEATURE_NAMES,
    FOREHAND_SIDE,
    INPUT_NAMES,
    RACKET_HAND,
    PoseFrame,
    ball_side,
    exact_stroke,
    hit_inputs,
    miss_level,
    pick_stroke,
)
from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.identity import players_by_track  # noqa: E402
from courtvision.evaluation.labels import (  # noqa: E402
    NEAR_TEAM,
    STROKE_GROUPS,
    load_labels,
)

MODEL_DIR = REPO_ROOT / "outputs" / "models"
LEFT_OUT = {"unsure"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", nargs="+", required=True, help="Labels files.")
    parser.add_argument("--folds", type=int, default=5, help="Rally folds.")
    parser.add_argument(
        "--model",
        choices=("boosted trees", "random forest", "logistic regression"),
        help="Model to save (default: the best in the rally folds). On IMG_1100, "
        "never trained on, logistic regression named 10 of 20 strokes right and "
        "17 of 20 groups, boosted trees 8 and 13.",
    )
    parser.add_argument(
        "--racket-hand",
        choices=("right", "left", "fastest"),
        default="right",
        help="The hitting wrist: the racket hand's, or the faster one per hit.",
    )
    parser.add_argument(
        "--ball",
        help="Name of the cached ball track to add the ball's features from, as "
        "in outputs/predictions/<clip>--tracks-<name>.json or --ball-<name>-*.json.",
    )
    parser.add_argument(
        "--test", nargs="+", default=[], help="Labels files to score on, not train."
    )
    return parser.parse_args()


def ball_of(stem: str, name: str | None):
    """segment -> the cached ball by frame, where seen; nothing without a cache."""
    tracks = PREDICTIONS_DIR / f"{stem}--tracks-{name}.json"
    whole = sorted(PREDICTIONS_DIR.glob(f"{stem}--ball-{name}-*.json"))
    if name is None or not (tracks.exists() or whole):
        return lambda segment: None
    if tracks.exists():
        segments = json.loads(tracks.read_text())["segments"]
        rows_of = lambda segment: segments[str(segment.start)]["ball"]  # noqa: E731
    else:
        rows = json.loads(whole[0].read_text())
        rows_of = lambda segment: rows  # noqa: E731
    return lambda segment: {
        int(f): (float(x), float(y))
        for f, x, y in rows_of(segment)
        if x is not None and segment.start <= f < segment.end
    }


def track_poses(pose, tracks, row_of) -> dict[int, dict[int, PoseFrame]]:
    """Each track's pose by frame."""
    by_track: dict[int, dict[int, PoseFrame]] = {}
    for frame, tracked in tracks.items():
        for track_id, box in tracked:
            row = row_of[id(box)]
            by_track.setdefault(track_id, {})[frame] = PoseFrame(
                pose["boxes"][row][:4], pose["points"][row], pose["scores"][row]
            )
    return by_track


def hitter_poses(by_track, player_of, player: int, frame: int):
    """The labelled player's poses, and whether the tracker named them."""
    named = [t for t, p in player_of.items() if p == player and t in by_track]
    near = [t for t in named if any(abs(f - frame) <= 2 for f in by_track[t])]
    if near:
        return by_track[near[0]], "tracked"
    present = [
        (np.mean(poses[f].box[[0, 2]]), track_id)
        for track_id, poses in by_track.items()
        for f in (frame,)
        if f in poses
    ]
    if len(present) != 2:
        return None, "missing"
    present.sort()
    return by_track[present[0 if player == 1 else 1][1]], "side"


def examples(
    paths: list[str], racket_hand: str | None = RACKET_HAND, ball: str | None = None
):
    """Each labelled near hit's inputs (INPUT_NAMES; the ball's are nan without
    a ball cache), stroke, rally and the ball's side of the body at contact."""
    rows, strokes, rallies, sources, sides = [], [], [], Counter(), []
    for path in paths:
        stem = Path(path).stem
        if not (POSE_DIR / f"{stem}--rtmpose-m.npz").exists():
            print(f"{stem}: no pose cache, left out")
            continue
        labels = load_labels(path)
        pose = load_pose(stem)
        segment_ball = ball_of(stem, ball)
        for segment in labels.segments:
            if segment.status != "label" or segment.rally_start is None:
                continue
            seen = segment_ball(segment)
            tracks, row_of = near_player_tracks(pose, segment, labels.fps)
            by_track = track_poses(pose, tracks, row_of)
            player_of = players_by_track(segment, tracks)
            estimate = (
                court_estimate(segment.court_points) if segment.court_points else None
            )
            for event in segment.events:
                if event.kind != "impact" or event.player not in NEAR_TEAM:
                    continue
                if not event.stroke or event.stroke in LEFT_OUT:
                    continue
                poses, source = hitter_poses(
                    by_track, player_of, event.player, event.frame
                )
                features = None
                if poses is not None:
                    features = hit_inputs(
                        poses,
                        event.frame,
                        labels.fps,
                        labels.height,
                        estimate,
                        seen,
                        racket_hand,
                    )
                if features is None:
                    sources["no pose"] += 1
                    continue
                sources[source] += 1
                rows.append(features)
                strokes.append(event.stroke)
                rallies.append(f"{stem}:{segment.start}")
                contact = poses[min(poses, key=lambda f: abs(f - event.frame))]
                sides.append(ball_side(contact, _ball_x(seen, event.frame)))
    return (
        np.array(rows),
        np.array(strokes),
        np.array(rallies),
        sources,
        np.array(sides),
    )


def _ball_x(seen, frame: int, reach: int = 3) -> float | None:
    near = [f for f in range(frame - reach, frame + reach + 1) if seen and f in seen]
    return seen[min(near, key=lambda f: abs(f - frame))][0] if near else None


POSE_ONLY = slice(0, len(FEATURE_NAMES))


def two_step(model, X, sides) -> np.ndarray:
    """Each hit's stroke: the model's group, then the rules inside it."""
    return np.array(
        [
            exact_stroke(group, row, side)[0]
            for group, row, side in zip(model.predict(X), X, sides, strict=True)
        ]
    )


def levels(strokes, predicted) -> str:
    count = Counter(
        miss_level(a, b, STROKE_GROUPS) for a, b in zip(strokes, predicted, strict=True)
    )
    group = np.mean(
        [
            STROKE_GROUPS[a] == STROKE_GROUPS[b]
            for a, b in zip(strokes, predicted, strict=True)
        ]
    )
    return f"{count['right']} | {count['close']} | {count['bad']} | {group:.0%}"


def two_step_report(X, strokes, rallies, sides, folds: int) -> str:
    """Rally-held-out scores of naming in two steps, with and without the ball,
    against the stroke model alone; returns the model with the fewest bad."""
    from sklearn.model_selection import GroupKFold

    groups_of = np.array([STROKE_GROUPS[s] for s in strokes])
    print("## two steps: the group by a model, the stroke by rules (#117)\n")
    print("| Model | Inputs | Right | Close | Bad | Group right |")
    print("| --- | --- | --- | --- | --- | --- |")
    bad = {}
    for name, make in models().items():
        for inputs, columns in (("pose", POSE_ONLY), ("pose + ball", slice(None))):
            predicted = np.empty(len(strokes), dtype=object)
            for train, test in GroupKFold(n_splits=folds).split(X, strokes, rallies):
                model = make().fit(X[train][:, columns], groups_of[train])
                named = model.predict(X[test][:, columns])
                predicted[test] = [
                    exact_stroke(g, X[row], sides[row])[0]
                    for g, row in zip(named, test, strict=True)
                ]
            print(f"| {name} | {inputs} | {levels(strokes, predicted)} |")
            if inputs == "pose + ball":
                bad[name] = sum(
                    miss_level(a, b, STROKE_GROUPS) == "bad"
                    for a, b in zip(strokes, predicted, strict=True)
                )
    print()
    return min(bad, key=bad.get)


def test_report(args, hand, X, strokes, sides) -> None:
    """Models trained on every --labels hit, scored on the --test files."""
    Xt, yt, _, sources, sides_t = examples(args.test, hand, args.ball)
    groups_of = np.array([STROKE_GROUPS[s] for s in strokes])
    clips = ", ".join(Path(p).stem for p in args.test)
    print(f"## on {len(yt)} hits never trained on: {clips}\n")
    print("| Model | Naming | Right | Close | Bad | Group right |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, make in models().items():
        direct = make().fit(X[:, POSE_ONLY], strokes).predict(Xt[:, POSE_ONLY])
        print(f"| {name} | the stroke from the pose | {levels(yt, direct)} |")
        for inputs, columns in (("pose", POSE_ONLY), ("pose + ball", slice(None))):
            model = make().fit(X[:, columns], groups_of)
            named = np.array(
                [
                    exact_stroke(g, row, side)[0]
                    for g, row, side in zip(
                        model.predict(Xt[:, columns]), Xt, sides_t, strict=True
                    )
                ]
            )
            print(f"| {name} | two steps, {inputs} | {levels(yt, named)} |")
    print()


def models():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "boosted trees": lambda: HistGradientBoostingClassifier(
            max_depth=3, min_samples_leaf=3, learning_rate=0.1, max_iter=150
        ),
        "random forest": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=1, random_state=0
            ),
        ),
        "logistic regression": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=0.5),
        ),
    }


def cross_validate(
    make, X, y, groups, folds: int, side_rule: bool = False
) -> np.ndarray:
    """Each hit's prediction from a model trained without its rally. With
    side_rule, the model's stroke on the racket wrist's side (pick_stroke)."""
    from sklearn.model_selection import GroupKFold

    predicted = np.empty(len(y), dtype=object)
    for train, test in GroupKFold(n_splits=folds).split(X, y, groups):
        model = make()
        model.fit(X[train], y[train])
        if not side_rule:
            predicted[test] = model.predict(X[test])
            continue
        for row, probabilities in zip(test, model.predict_proba(X[test]), strict=True):
            predicted[row] = pick_stroke(model.classes_, probabilities, X[row])[0]
    return predicted


def side_of(stroke: str) -> str | None:
    if stroke in FOREHAND_SIDE:
        return "forehand"
    return "backhand" if stroke in BACKHAND_SIDE else None


def side_swaps(y, predicted) -> str:
    """Forehand-side strokes called backhand-side ones or the other way round."""
    pairs = [
        (side_of(a), side_of(b))
        for a, b in zip(y, predicted, strict=True)
        if side_of(a) and side_of(b)
    ]
    return f"{sum(a != b for a, b in pairs)} of {len(pairs)}"


def side_rule_report(X, strokes, rallies, folds: int, plain: dict) -> None:
    """How often the racket wrist's side of the body gives the stroke's side, and
    the stroke models with and without that rule."""
    side = X[:, FEATURE_NAMES.index("wrist_side")]
    known = [
        (side_of(s), "forehand" if v > 0 else "backhand")
        for s, v in zip(strokes, side, strict=True)
        if side_of(s) and not np.isnan(v)
    ]
    right = sum(a == b for a, b in known)
    print("## stroke, with the side rule\n")
    print(
        f"The racket wrist's side of the body gives the stroke's side right for "
        f"{right} of {len(known)} forehand- or backhand-side hits where it is "
        f"seen ({int(np.isnan(side).sum())} of {len(X)} hits: hidden).\n"
    )
    print("| Model | Right | Side swaps | With the rule: right | Side swaps |")
    print("| --- | --- | --- | --- | --- |")
    for name, make in models().items():
        ruled = cross_validate(make, X, strokes, rallies, folds, side_rule=True)
        cells = (
            name,
            f"{np.mean(plain[name] == strokes):.0%}",
            side_swaps(strokes, plain[name]),
            f"{np.mean(ruled == strokes):.0%}",
            side_swaps(strokes, ruled),
        )
        print("| " + " | ".join(cells) + " |")
    print()


def per_class(y, predicted) -> list[str]:
    lines = ["| Class | Labelled | Predicted | Right | Precision | Recall |"]
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for name, count in Counter(y).most_common():
        made = int(np.sum(predicted == name))
        right = int(np.sum((predicted == name) & (y == name)))
        precision = f"{right / made:.0%}" if made else "–"
        cells = (name, count, made, right, precision, f"{right / count:.0%}")
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return lines


def main() -> None:
    args = parse_args()
    hand = None if args.racket_hand == "fastest" else args.racket_hand
    X_all, strokes, rallies, sources, sides = examples(args.labels, hand, args.ball)
    X = X_all[:, POSE_ONLY]
    groups_of = np.array([STROKE_GROUPS[s] for s in strokes])
    print(
        f"{len(X)} hits from {len(set(rallies))} rallies; hitter pose: {dict(sources)}"
    )
    print(f"Strokes: {dict(Counter(strokes).most_common())}")
    print(f"Groups: {dict(Counter(groups_of).most_common())}\n")
    over_head = FEATURE_NAMES.index("wrist_over_head")
    for target, y in (("stroke", strokes), ("group", groups_of)):
        common = Counter(y).most_common(1)[0][0]
        print(f"## {target}\n")
        print("| Model | Right (rallies held out) |")
        print("| --- | --- |")
        print(f"| always {common} | {np.mean(y == common):.0%} |")
        if target == "group":
            other = next(g for g, _ in Counter(y).most_common() if g != "overhead")
            above = np.nan_to_num(X[:, over_head], nan=-1) > 0
            rule = np.where(above, "overhead", other)
            name = f"wrist above head = overhead, else {other}"
            print(f"| {name} | {np.mean(rule == y):.0%} |")
        results = {}
        for name, make in models().items():
            predicted = cross_validate(make, X, y, rallies, args.folds)
            results[name] = predicted
            line = f"| {name} | {np.mean(predicted == y):.0%}"
            if target == "stroke":
                as_group = np.array([STROKE_GROUPS[p] for p in predicted])
                line += f" (its group right: {np.mean(as_group == groups_of):.0%})"
            print(line + " |")
        best = max(results, key=lambda n: np.mean(results[n] == y))
        print(f"\nBest: {best}\n")
        if args.model:
            best = args.model
            print(f"Saving {best}, as asked\n")
        print("\n".join(per_class(y, results[best])) + "\n")
        _save(models()[best](), X, y, target, best)
        if target == "stroke":
            side_rule_report(X, strokes, rallies, args.folds, results)
    if args.ball:
        best = two_step_report(X_all, strokes, rallies, sides, args.folds)
        best = args.model or best
        _save(models()[best](), X_all, groups_of, "two_step", best, INPUT_NAMES)
    if args.test:
        test_report(args, hand, X_all, strokes, sides)


def _save(model, X, y, target: str, name: str, features=FEATURE_NAMES) -> None:
    import joblib

    model.fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"shot_{target}.joblib"
    joblib.dump({"model": model, "features": features, "name": name}, path)
    print(f"Saved {path.relative_to(REPO_ROOT)} ({name}, all {len(y)} hits)\n")


if __name__ == "__main__":
    main()
