"""Run the badge demo, or pass a video file and click points to track together."""

import argparse
from math import isfinite
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ is None:
    sys.path.insert(0, str(ROOT))

from torch_modular_tracking import Tracker, TrackingError
from torch_modular_tracking.utils import load_config, opencv


VIDEO = ROOT / "examples/polygon.mp4"
# (x, y) vertices on the first frame.
HEXAGON = [(97, 192), (155, 92), (271, 92), (329, 192), (271, 292), (155, 292)]


@torch.inference_mode()
def track(frames, tracker, points=HEXAGON, *, padding=0, rgb=False):
    """Initialize on the first image, then yield each image and its tracked points."""
    for number, image in enumerate(frames, start=1):
        frame = opencv.tracking_frame(image, rgb)
        try:
            if number == 1:
                if points is None:
                    points, padding = opencv.select_points(image, padding)
                vertices = tracker.initialize(frame, points, padding=padding)
            else:
                vertices = tracker.update(frame)
        except (TrackingError, ValueError) as exc:
            raise TrackingError(f"Frame {number}: {exc}") from exc
        yield image, vertices


def main():
    args = parse_args()
    tracker = Tracker(**load_config(args.config))
    with opencv.open_video(args.video) as (frames, fps):
        results = track(frames, tracker, args.points, padding=args.padding, rgb=args.rgb)
        opencv.play(results, fps, args.output)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="offline video; click on its first frame")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/polygon.yaml",
                        help="YAML preset or compatible MTF .cfg file or directory")
    parser.add_argument("--rgb", action="store_true", help="track all three RGB channels")
    parser.add_argument("--output", type=Path, help="save an annotated MP4 instead of displaying it")
    parser.add_argument("--padding", type=float, default=0, metavar="PX",
                        help="square radius around each point; use positive padding for a single point")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--select", action="store_true", help="click points on the first frame")
    selection.add_argument("--points", type=float, nargs="+", metavar="XY",
                           help="x y pairs in any order; two unpadded points define a rectangle")
    args = parser.parse_args()
    if not isfinite(args.padding) or args.padding < 0:
        parser.error("--padding must be finite and nonnegative")
    interactive = opencv.can_display()
    use_badge = args.video is None or (not interactive and args.video.resolve() == VIDEO)
    args.video = args.video or VIDEO
    if args.points:
        if len(args.points) % 2:
            parser.error("--points needs complete x y pairs")
        args.points = list(zip(args.points[::2], args.points[1::2]))
    elif use_badge and not args.select:
        args.points = HEXAGON

    if not interactive:
        if args.points is None:
            parser.error("provide --points X1 Y1 ... when no display is available")
        args.output = args.output or ROOT / "runs/polygon.mp4"
    if args.output and args.output.resolve() == args.video.resolve():
        parser.error("choose a different file for --output")
    return args


if __name__ == "__main__":
    try:
        main()
    except (OSError, TrackingError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
