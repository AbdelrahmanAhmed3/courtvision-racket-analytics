"""Fine-tune the WASB ball tracker on a clip's hand-labelled ball (#79).

A first check of whether fine-tuning on padel helps at all: the rallies of one
clip with the ball labelled on every frame (label_ball.py) are split by rally,
never a rally in two parts:

- train: the model learns from these;
- check: 2 rallies picking the epoch to keep (the best F1 there);
- test: 5 rallies scored once, against the tennis weights on the same frames.

The model sees our court only (detectors.court_crop), as it will when it runs.
A seen ball is a small round peak in the target heat map; hidden and out frames
are an empty one ("no ball here"). A seen ball outside the kept part of the
picture is left out of the loss. --layers all trains every layer at a small
learning rate; --layers late keeps the early, feature-making layers as tennis
taught them and trains the last stage and the output layer.

Scores, frame by frame, as for the tracker (reports/ball_tracker.md): right
(within 10 px of the label), wrong place, missed, and a ball where none is seen
(on hidden and out frames).

Example (needs the train extra and the clip):
    python scripts/finetune_wasb.py --labels evaluation/labels/IMG_1089.json \
        --video ~/Downloads/IMG_1089.MOV --layers all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import dist
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from courtvision.detectors.court_crop import court_crop  # noqa: E402
from courtvision.detectors.tracknet_adapter import get_device  # noqa: E402
from courtvision.detectors.wasb_adapter import (  # noqa: E402
    DEFAULT_WASB_WEIGHTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    WASB_FRAMES,
    WASB_INPUT_SIZE,
    ensure_wasb_weights,
    heatmap_peak,
    load_wasb_model,
)
from courtvision.evaluation.ball_labels import (  # noqa: E402
    SEEN,
    ball_labels_path,
    load_ball_labels,
    rally_frames,
)
from courtvision.evaluation.court import court_estimate  # noqa: E402
from courtvision.evaluation.labels import load_labels  # noqa: E402

OUT_DIR = REPO_ROOT / "outputs" / "finetune"
RIGHT_PX = 10.0
SIGMA = 2.5  # the target peak's width, in heat map pixels
# Rally positions (in clip order) held out: spread over the clip.
TEST_RALLIES = (2, 5, 8, 11, 14)
CHECK_RALLIES = (0, 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", required=True, help="The clip's labels JSON.")
    parser.add_argument("--video", required=True, help="The clip.")
    parser.add_argument("--layers", choices=("all", "late"), default="all")
    parser.add_argument("--epochs", type=int, default=8)
    # WASB works at full resolution: a batch of 8 triplets needs over 10 GB for
    # the backward pass. 2 at a time, added up over 4 batches, is the same step.
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, help="Default: 1e-4 all, 5e-4 late.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wasb-weights", default=str(DEFAULT_WASB_WEIGHTS))
    return parser.parse_args()


class Rally:
    """One rally's frames as the model sees them, and its labels on them."""

    def __init__(self, start, frames, crop, rows, marks, width, height):
        self.start, self.frames, self.crop, self.rows = start, frames, crop, rows
        x0, y0, x1, y1 = crop.box
        self.scale = (WASB_INPUT_SIZE[0] / (x1 - x0), WASB_INPUT_SIZE[1] / (y1 - y0))
        self.marks = marks  # frame -> BallMark
        self.size = (width, height)

    def target(self, frame: int) -> tuple[tuple[float, float] | None, bool]:
        """(the ball in heat map pixels or None, whether the frame is trained)."""
        mark = self.marks.get(frame)
        if mark is None:
            return None, False
        if mark.state != SEEN:
            return None, True
        if not self.crop.contains(mark.x, mark.y):
            return None, False  # our ball, blacked out: neither ball nor none
        x0, y0 = self.crop.box[:2]
        return ((mark.x - x0) * self.scale[0], (mark.y - y0) * self.scale[1]), True

    def to_picture(self, x: float, y: float) -> tuple[float, float]:
        x0, y0 = self.crop.box[:2]
        return x0 + x / self.scale[0], y0 + y / self.scale[1]


def load_rallies(args) -> tuple[list[Rally], np.ndarray]:
    """The clip's rallies, with every rally frame cropped and resized, cached."""
    labels = load_labels(args.labels)
    ball = load_ball_labels(ball_labels_path(args.labels))
    by_start = {s.start: s for s in labels.segments}
    spans = [(start, frames) for start, frames in rally_frames(labels).items()]
    total = sum(len(frames) for _, frames in spans)
    stem = Path(args.labels).stem
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / f"{stem}--frames-{WASB_INPUT_SIZE[0]}x{WASB_INPUT_SIZE[1]}.npy"
    shape = (total, WASB_INPUT_SIZE[1], WASB_INPUT_SIZE[0], 3)
    fresh = not cache.exists()
    pixels = np.lib.format.open_memmap(
        cache, mode="w+" if fresh else "r", dtype=np.uint8, shape=shape
    )
    capture = cv2.VideoCapture(str(Path(args.video).expanduser()))
    rallies, row = [], 0
    for start, frames in spans:
        segment = by_start[start]
        crop = court_crop(
            court_estimate(segment.court_points), (labels.width, labels.height)
        )
        rows = {}
        if fresh:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frames.start)
        for frame in frames:
            if fresh:
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Could not read frame {frame}")
                pixels[row] = cv2.resize(crop.apply(image), WASB_INPUT_SIZE)
            rows[frame] = row
            row += 1
        marks = ball.rallies.get(start, {})
        rallies.append(
            Rally(start, frames, crop, rows, marks, labels.width, labels.height)
        )
    capture.release()
    if fresh:
        pixels.flush()
        print(f"Cached {total} frames to {cache}")
    return rallies, np.load(cache, mmap_mode="r")


def model_input(pixels: np.ndarray, rows: list[int], flip: bool = False):
    """Three frames, BGR uint8, as WASB's normalised 9-channel input."""
    images = []
    for row in rows:
        image = pixels[row][:, ::-1] if flip else pixels[row]
        rgb = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
        images.append((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD)
    return np.concatenate(images, axis=2).transpose(2, 0, 1)


def heat_target(ball, flip: bool) -> np.ndarray:
    width, height = WASB_INPUT_SIZE
    if ball is None:
        return np.zeros((height, width), np.float32)
    x, y = ball
    if flip:
        x = width - 1 - x
    xs, ys = np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    return np.exp(
        -((xs[None] - x) ** 2 + (ys[:, None] - y) ** 2) / (2 * SIGMA**2)
    ).astype(np.float32)


def triplets(rally: Rally, step: int) -> list[list[int]]:
    frames = list(rally.frames)
    return [
        frames[i : i + WASB_FRAMES]
        for i in range(0, len(frames) - WASB_FRAMES + 1, step)
    ]


def weighted_bce(torch, logits, target, mask):
    """TrackNetV2's loss: errors near the ball and away from it weigh alike."""
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    loss = -(
        (1 - p) ** 2 * target * torch.log(p) + p**2 * (1 - target) * torch.log(1 - p)
    )
    per_frame = loss.mean(dim=(2, 3))
    return (per_frame * mask).sum() / mask.sum().clamp(min=1)


def predict(torch, model, device, pixels, rally: Rally) -> dict:
    """The ball on each rally frame, as the tracker runs: three frames at a time."""
    model.eval()
    found = {}
    frames = list(rally.frames)
    with torch.no_grad():
        for i in range(0, len(frames), WASB_FRAMES):
            group = frames[i : i + WASB_FRAMES]
            padded = group + [group[-1]] * (WASB_FRAMES - len(group))
            x = model_input(pixels, [rally.rows[f] for f in padded])
            logits = model(torch.from_numpy(x[None]).to(device))[0]
            heat = logits.sigmoid()[0].cpu().numpy()
            for frame, heatmap in zip(group, heat, strict=False):
                peak = heatmap_peak(heatmap)
                if peak is not None:
                    found[frame] = rally.to_picture(peak[0], peak[1])
    return found


def score(rallies, found_by_rally) -> dict:
    counts = dict.fromkeys(("seen", "none", "right", "wrong", "missed", "made_up"), 0)
    for rally in rallies:
        found = found_by_rally[rally.start]
        for frame, mark in rally.marks.items():
            ball = found.get(frame)
            if mark.state == SEEN:
                counts["seen"] += 1
                if ball is None:
                    counts["missed"] += 1
                elif dist(ball, (mark.x, mark.y)) <= RIGHT_PX:
                    counts["right"] += 1
                else:
                    counts["wrong"] += 1
            else:
                counts["none"] += 1
                counts["made_up"] += ball is not None
    reported = counts["right"] + counts["wrong"] + counts["made_up"]
    precision = counts["right"] / max(reported, 1)
    recall = counts["right"] / max(counts["seen"], 1)
    counts["f1"] = 2 * precision * recall / max(precision + recall, 1e-9)
    return counts


def line(name: str, s: dict) -> str:
    return (
        f"| {name} | {s['right'] / s['seen']:.0%} | {s['wrong'] / s['seen']:.0%} | "
        f"{s['missed'] / s['seen']:.0%} | {s['made_up'] / max(s['none'], 1):.0%} | "
        f"{s['f1']:.2f} |"
    )


def main() -> None:
    import torch

    args = parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = get_device(args.device)
    rallies, pixels = load_rallies(args)
    test = [rallies[i] for i in TEST_RALLIES]
    check = [rallies[i] for i in CHECK_RALLIES]
    train = [r for i, r in enumerate(rallies) if i not in TEST_RALLIES + CHECK_RALLIES]
    print(
        f"Rallies: {len(train)} train, {len(check)} check, {len(test)} test; "
        f"layers: {args.layers}"
    )

    weights = ensure_wasb_weights(args.wasb_weights)
    tennis = load_wasb_model(weights, device)
    before_check = score(
        check, {r.start: predict(torch, tennis, device, pixels, r) for r in check}
    )
    before_test = score(
        test, {r.start: predict(torch, tennis, device, pixels, r) for r in test}
    )

    model = load_wasb_model(weights, device)
    late = ("transition3", "stage4", "final_layers")
    for name, parameter in model.named_parameters():
        parameter.requires_grad = args.layers == "all" or name.startswith(late)
    lr = args.lr or (1e-4 if args.layers == "all" else 5e-4)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trained, lr=lr, weight_decay=1e-4)
    samples = [(r, t) for r in train for t in triplets(r, 1)]
    print(f"{len(samples)} training triplets, {len(trained)} parameter tensors trained")

    print("\n| Epoch | Loss | Check: right | wrong | missed | made up | F1 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    best = (
        before_check["f1"],
        0,
        {k: v.clone() for k, v in model.state_dict().items()},
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Batch statistics from 2 triplets would be noise: every batch norm
        # keeps tennis' statistics (its scale and shift are still trained).
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
        order, losses, began = rng.permutation(len(samples)), [], time.time()
        optimiser.zero_grad()
        for step, i in enumerate(range(0, len(order), args.batch), start=1):
            batch = [samples[j] for j in order[i : i + args.batch]]
            flips = rng.random(len(batch)) < 0.5
            x = np.stack(
                [
                    model_input(pixels, [r.rows[f] for f in frames], flip)
                    for (r, frames), flip in zip(batch, flips, strict=True)
                ]
            )
            targets, masks = [], []
            for (r, frames), flip in zip(batch, flips, strict=True):
                per_frame = [r.target(f) for f in frames]
                targets.append([heat_target(ball, flip) for ball, _ in per_frame])
                masks.append([float(used) for _, used in per_frame])
            logits = model(torch.from_numpy(x).to(device))[0]
            loss = weighted_bce(
                torch,
                logits,
                torch.from_numpy(np.array(targets)).to(device),
                torch.tensor(masks, device=device),
            )
            (loss / args.accumulate).backward()
            if step % args.accumulate == 0:
                optimiser.step()
                optimiser.zero_grad()
            losses.append(float(loss))
        result = score(
            check, {r.start: predict(torch, model, device, pixels, r) for r in check}
        )
        print(
            line(
                f"{epoch} ({time.time() - began:.0f} s) | {np.mean(losses):.5f}", result
            ),
            flush=True,
        )
        if result["f1"] > best[0]:
            best = (
                result["f1"],
                epoch,
                {k: v.clone() for k, v in model.state_dict().items()},
            )

    model.load_state_dict(best[2])
    path = REPO_ROOT / "outputs" / "models" / f"wasb_padel_{args.layers}.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)
    after_test = score(
        test, {r.start: predict(torch, model, device, pixels, r) for r in test}
    )
    print(f"\nKept epoch {best[1]} (0: the tennis weights), saved to {path}")
    print("\nTest rallies (never seen in training or for picking the epoch):")
    print("| Weights | Right | Wrong place | Missed | Ball made up | F1 |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(line("tennis (WASB)", before_test))
    print(line(f"padel, {args.layers} layers", after_test))
    print("\nPer test rally (right / made up):")
    for rally in test:
        b = score([rally], {rally.start: predict(torch, tennis, device, pixels, rally)})
        a = score([rally], {rally.start: predict(torch, model, device, pixels, rally)})
        print(
            f"  rally at {rally.start}: {b['right'] / b['seen']:.0%} / "
            f"{b['made_up'] / max(b['none'], 1):.0%} -> {a['right'] / a['seen']:.0%} / "
            f"{a['made_up'] / max(a['none'], 1):.0%}"
        )
    summary = {
        "layers": args.layers,
        "epoch": best[1],
        "before": before_test,
        "after": after_test,
    }
    (OUT_DIR / f"result-{args.layers}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
