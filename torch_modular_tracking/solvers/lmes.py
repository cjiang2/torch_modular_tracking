import torch

from ..errors import TrackingError
from ..ops.polygons import convex_hull, inside_polygon
from ..ops.sampling import in_frame
from ..warps import Affine, Homography, Translation
from .esm import ESM


def _flow_image(frame):
    """Only the optical flow stage needs 8-bit grayscale."""
    gray = frame.detach().squeeze(0)
    if gray.ndim == 3:
        red, green, blue = gray
        gray = .299 * red + .587 * green + .114 * blue
    lo, hi = gray.aminmax()
    if (lo >= -4) & (hi <= 4):  # Unit-range or normalized input.
        gray = (gray - lo) * (255 / (hi - lo).clamp_min(1e-6))
    return gray.round().clamp_(0, 255).byte().cpu().numpy()


def _flow_grid(points):
    """Select the centers of MTF's 10 × 10 cells inside the tracked polygon."""
    lo, hi = points.aminmax(dim=0)
    axis = (torch.arange(10, device=points.device, dtype=points.dtype) + .5) / 10
    grid = lo + torch.cartesian_prod(axis, axis).flip(1) * (hi - lo)
    return grid[inside_polygon(convex_hull(points), grid)]


class LMES(ESM):
    """Estimate frame-to-frame motion with LMedS, then refine against the fixed template."""

    def prepare_reference(self, frame, points):
        reference = super().prepare_reference(frame, points)
        reference["flow_grid"] = _flow_grid(points)
        self._previous_gray = _flow_image(frame)
        self._prediction = None
        return reference

    def _track_grid(self, previous, current, points):
        import cv2

        src = points.detach().float().cpu().numpy()
        if not len(src):
            return src, src
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, self.max_iters, 1e-4)
        lk = dict(winSize=(25, 25), maxLevel=2, criteria=criteria)
        dst, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, src, None, **lk)
        back, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, dst, None, **lk)

        # MTF thresholds the squared distance back to each starting point.
        valid = (forward & backward).ravel().astype(bool)
        valid &= ((back - src) ** 2).sum(axis=1) <= 2
        return src[valid], dst[valid]

    def _estimate_motion(self, src, dst):
        import cv2
        import numpy as np

        if len(src) < 4:
            return None
        if isinstance(self.warp, Translation):
            # Each observed shift is a candidate. Pick the one with least median error.
            shifts = dst - src
            errors = ((shifts[:, None] - shifts) ** 2).sum(axis=2)
            matrix = np.eye(3)
            matrix[:2, 2] = shifts[np.median(errors, axis=1).argmin()]
            return matrix

        fit = dict(method=cv2.LMEDS, maxIters=10000, confidence=.995)
        if isinstance(self.warp, Homography):
            return cv2.findHomography(src, dst, **fit)[0]
        estimate = cv2.estimateAffine2D if isinstance(self.warp, Affine) else cv2.estimateAffinePartial2D
        matrix, _ = estimate(src, dst, **fit)
        return None if matrix is None else np.vstack((matrix, [0, 0, 1]))

    def _initial_pose(self, frame, points, state, motion):
        if motion is None:
            return state
        # Flow acts on the previous image coordinates, hence left composition.
        try:
            pose = self.warp.from_matrix(state.new_tensor(motion) @ self.warp.to_matrix(state))
            return pose if in_frame(self.warp(points, pose), frame) else state
        except TrackingError:
            return state  # A singular fit or projective horizon cannot seed ESM.

    def _flow_source(self, state):
        # A preview is not an update. Use its image only if its pose is fed back.
        if self._prediction is not None:
            predicted, gray = self._prediction
            if torch.equal(state, predicted.to(state)):
                return gray
        return self._previous_gray

    def forward(self, frame, reference, state):
        previous = self._flow_source(state)
        current = _flow_image(frame)
        grid = self.warp(reference["flow_grid"], state)
        src, dst = self._track_grid(previous, current, grid)
        motion = self._estimate_motion(src, dst)
        seed = self._initial_pose(frame, reference["points"], state, motion)
        pose = super().forward(frame, reference, seed)

        if torch.is_inference_mode_enabled():
            # The public pose can have lower precision than the homography solve.
            self._previous_gray = previous
            self._prediction = pose.to(reference.get("vertices", state), copy=True), current
        return pose
