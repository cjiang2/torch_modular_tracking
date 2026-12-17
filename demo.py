"""Run the badge demo, or pass a video file and click points to track together."""

import argparse
from math import cos, isfinite, sin, tau
from pathlib import Path

import cv2
import torch

from torch_modular_tracking import Tracker, TrackingError
from torch_modular_tracking.utils import load_config, opencv


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "examples/polygon.mp4"
OCTAGON = [(94, 137), (146, 103), (276, 103), (318, 146),
           (318, 240), (272, 281), (138, 281), (94, 236)]
GEL_VIDEO = ROOT / "examples/gel.mp4"
GEL_RIM = [(493 + 235 * cos(tau * i / 32), 399 + 232 * sin(tau * i / 32))
           for i in range(32)]


def frame_transform(normalize, rgb):
    """Build the optional tracking transform once per video."""
    if normalize is None:
        return None
    from torchvision import transforms as T

    if normalize == "inception":
        mean = std = (.5,) * (3 if rgb else 1)
    elif normalize == "imagenet":
        if rgb:
            mean, std = (.485, .456, .406), (.229, .224, .225)
        else:
            mean, std = (.449,), (.226,)
    else:
        raise ValueError(f"Unknown normalization: {normalize}")
    return T.Compose([T.ConvertImageDtype(torch.float32), T.Normalize(mean, std)])


@torch.inference_mode()
def track(frames, tracker, points=OCTAGON, *, padding=0, rgb=False, blur=1, transform=None):
    """Initialize on the first image, then yield each image and its tracked points."""
    for number, image in enumerate(frames, start=1):
        # Suppress fine print during fast motion, keeping playback sharp.
        source = cv2.blur(image, (blur, blur)) if blur > 1 else image
        frame = opencv.tracking_frame(source, rgb)
        if transform is not None:
            frame = transform(frame)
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
        results = track(frames, tracker, args.points, padding=args.padding, rgb=args.rgb,
                        blur=args.blur, transform=frame_transform(args.normalize, args.rgb))
        opencv.play(results, fps, args.output)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="offline video; click on its first frame")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml",
                        help="YAML preset or compatible MTF .cfg file or directory")
    parser.add_argument("--rgb", action="store_true", help="track all three RGB channels")
    parser.add_argument("--normalize", choices=("imagenet", "inception"),
                        help="normalize tracking tensors with torchvision (default: raw pixels)")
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
    args.blur = 1
    if args.points:
        if len(args.points) % 2:
            parser.error("--points needs complete x y pairs")
        args.points = list(zip(args.points[::2], args.points[1::2]))
    elif args.video.resolve() == GEL_VIDEO and not args.select:
        args.points = GEL_RIM
        args.blur = 21
    elif use_badge and not args.select:
        args.points = OCTAGON

    if not interactive:
        if args.points is None:
            parser.error("provide --points X1 Y1 ... when no display is available")
        args.output = args.output or ROOT / "runs" / f"{args.video.stem}_tracked.mp4"
    if args.output and args.output.resolve() == args.video.resolve():
        parser.error("choose a different file for --output")
    return args


if __name__ == "__main__":
    try:
        main()
    except (OSError, TrackingError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
