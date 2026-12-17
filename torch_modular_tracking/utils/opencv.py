"""Optional OpenCV helpers for video input, point selection and playback."""

from contextlib import contextmanager
import os
import sys

import cv2
import numpy as np
import torch

from ..ops.polygons import prepare_region


def can_display():
    if sys.platform == "linux" and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return False
    return not hasattr(cv2, "currentUIFramework") or bool(cv2.currentUIFramework())


def tracking_frame(image, rgb: bool = False) -> torch.Tensor:
    """Convert a BGR image to a channel-first grayscale or RGB tensor."""
    pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB if rgb else cv2.COLOR_BGR2GRAY)
    frame = torch.from_numpy(pixels)
    return frame.movedim(-1, 0) if rgb else frame[None]


def _video_frames(video):
    ok, image = video.read()
    if not ok:
        raise OSError("could not read the first video frame")
    while ok:
        yield image
        ok, image = video.read()


@contextmanager
def open_video(path):
    """Yield a BGR frame iterator and FPS. Release the video even on early exit."""
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise OSError(f"Cannot open {path}")
        yield _video_frames(video), video.get(cv2.CAP_PROP_FPS) or 30
    finally:
        video.release()


def draw_selection(image, points, outline=None, *, valid=True):
    """Draw landmarks separately from the outline, never connecting them in click order."""
    if outline is not None:
        polygon = np.rint(outline).astype(np.int32)
        cv2.polylines(image, [polygon], True, (255, 215, 40), 2, cv2.LINE_AA)
    color = (164, 255, 67) if valid else (45, 173, 255)
    for point in np.rint(points).astype(np.int32):
        cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)


def select_points(image, padding=0):
    """Preview the sampling hull and return the clicks and chosen padding."""
    points = []
    valid = False
    window = "Click points | Right-click undo | [ ] padding | Enter track | Esc cancel"

    def redraw():
        nonlocal valid
        preview = image.copy()
        try:
            vertices, polygon = prepare_region(torch.tensor(points, dtype=torch.float32), padding)
        except ValueError:
            valid = False
            draw_selection(preview, points, valid=False)
            status = "Add points or padding"
        else:
            valid = True
            draw_selection(preview, points, polygon.numpy())
            status = f"Tracking {len(vertices)}"
        label = f"Padding: {padding:g} px | {status}"
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(preview, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, color, thickness, cv2.LINE_AA)
        cv2.imshow(window, preview)

    def click(event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
        else:
            return
        redraw()

    print(window)
    # Qt's expanded window opens a context menu on right-click, swallowing
    # the click after undo. Use the plain image window for selection.
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(window, click)
    try:
        redraw()
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("["), ord("]")):
                padding = max(0, padding + (1 if key == ord("]") else -1))
                redraw()
            if key in (10, 13) and valid:
                return points, padding
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit
    finally:
        cv2.destroyWindow(window)


def mp4_writer(path, fps, size):
    """Accept OpenCV BGR frames and write a browser-compatible H.264 MP4."""
    from imageio_ffmpeg import write_frames

    writer = write_frames(
        str(path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p", macro_block_size=1, quality=None,
        output_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-profile:v", "baseline",
                       "-crf", "16", "-movflags", "+faststart"],
    )
    next(writer)
    return writer


def play(frames, fps, output):
    window = "Tracking | h toggle outline | q or Esc to quit"
    writer = None
    boundary = None
    show_outline = True
    try:
        for image, vertices in frames:
            points = vertices.float().cpu().numpy()
            if boundary is None:
                # All landmarks share one warp, so their hull order is fixed.
                boundary = cv2.convexHull(points, returnPoints=False).ravel()
            outline = points[boundary] if show_outline and len(boundary) >= 3 else None
            draw_selection(image, points, outline)
            if output:
                if writer is None:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    size = image.shape[1], image.shape[0]
                    writer = mp4_writer(output, fps, size)
                    print(f"Saving annotated video to {output}")
                writer.send(image)
            else:
                cv2.imshow(window, image)
                key = cv2.waitKey(max(1, round(1000 / fps))) & 0xFF
                if key == ord("h"):
                    show_outline = not show_outline
                if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if writer is not None:
            writer.close()
        elif not output:
            cv2.destroyAllWindows()
