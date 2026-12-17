# torch-modular-tracking

A minimal port of [Modular Tracking Framework](https://sites.ualberta.ca/~vis/mtf/index.html). Apply registration-based motion tracking to a point, rectangle, or polygon in a video, all in PyTorch.

<p align="center">
  <img src="assets/book3.gif" alt="Book3: tracking the book cover as it moves closer to the camera">
  <img src="assets/gel.gif" alt="Gel: tracking the rim of a moving jar lid">
  <img src="assets/polygon.gif" alt="Polygon: tracking a rotating octagon as it dims and passes behind a bar">
</p>

## Quick start

From the repository root, install the demo dependencies and run the demo on your video (Python 3.10+):

```sh
python -m pip install -e ".[demo]"
python demo.py my-video.mp4
```

Click points on the first frame and press **Enter** to start tracking.

## Use the tracker in Python

`Tracker` accepts PyTorch tensors from any image pipeline. Use a fixed frame shape: `(1, H, W)` for grayscale or `(3, H, W)` for RGB.

Here we use OpenCV to read `examples/book3.mp4` and track a polygon around the book cover.

```python
import cv2
import torch

from torch_modular_tracking import Tracker


def video_frames(path):
    video = cv2.VideoCapture(path)
    try:
        while True:
            ok, image = video.read()
            if not ok:
                break
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            yield torch.from_numpy(gray).unsqueeze(0)
    finally:
        video.release()


tracker = Tracker(appearance="ncc", solver="esm", warp="homography")
polygon = [(97, 41), (177, 38), (184, 140), (101, 143)]
frames = video_frames("examples/book3.mp4")

tracker.initialize(next(frames), polygon)
for frame in frames:
    polygon = tracker.update(frame)
    print(polygon)
```

Select points in any order. By default, the tracker uses a rectangle for two points and the convex hull for three or more. With `padding > 0`, it places a square around each point and computes the convex hull of all the squares. Try it in the [interactive demo](#quick-start).
