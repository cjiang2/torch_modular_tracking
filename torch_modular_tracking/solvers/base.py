from math import isfinite

import torch
from torch import Tensor, nn

from ..appearance import BaseAM
from ..errors import TrackingError
from ..ops.sampling import in_frame, sample, sample_with_gradient
from ..warps import BaseSSM


class BaseSM(nn.Module):
    """First-order alignment of a fixed reference grid to a grayscale frame."""

    def __init__(self, appearance: BaseAM, warp: BaseSSM, *, max_iters=30, epsilon=0.01):
        super().__init__()
        if type(max_iters) is not int or max_iters < 1:
            raise ValueError("max_iters must be a positive integer")
        if type(epsilon) not in (float, int) or not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be a nonnegative finite pixel distance")
        self.appearance = appearance
        self.warp = warp
        self.max_iters = max_iters
        self.epsilon = epsilon

    def prepare(self, frame: Tensor, points: Tensor) -> Tensor:
        """Sample the template and let inverse methods cache fixed derivatives."""
        return sample(frame, points)

    def template_linearization(self, frame, points):
        template, gradient = sample_with_gradient(frame, points)
        pixels = self.warp.pixel_jacobian(points, self.warp.identity(points), gradient)
        # At identity both patches equal T. Varying T reverses the residual sign.
        _, jacobian = self.appearance.linearize(template, template, pixels)
        return template, -jacobian

    def compositional_pixels(self, points, state, gradient):
        # W_state(W_delta(x)): move the gradient to reference coordinates first.
        spatial = self.warp.spatial_jacobian(points, state)
        local = (gradient[:, None, :] @ spatial).squeeze(1)
        return self.warp.pixel_jacobian(points, self.warp.identity(points), local)

    @staticmethod
    def factor(jacobian: Tensor) -> tuple[Tensor, Tensor]:
        """Thin QR of an N×D Jacobian, rejecting underconstrained motion."""
        # Translation and perspective columns can differ by many orders of
        # magnitude. Balance them for QR, then restore their units in R.
        scale = jacobian.norm(dim=0)
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise TrackingError("singular or invalid image gradients in the tracked region")
        q, r = torch.linalg.qr(jacobian / scale)
        # Account for interpolation roundoff across N samples, not just D rows of R.
        rtol = max(len(jacobian) ** 0.5, r.shape[1]) * torch.finfo(r.dtype).eps
        if torch.linalg.matrix_rank(r, rtol=rtol) < jacobian.shape[1]:
            raise TrackingError("the tracked region cannot constrain this motion")
        return q, r * scale

    def solve(self, residual: Tensor, jacobian: Tensor) -> Tensor:
        # r = current − template, so J delta should approximate −r.
        # Solve by QR to avoid squaring J's condition number.
        q, r = self.factor(jacobian)
        rhs = -(q.T @ residual)
        return torch.linalg.solve_triangular(r, rhs[:, None], upper=True).squeeze(1)

    def step(self, frame, points, template, state, warped):
        raise NotImplementedError

    def forward(self, frame: Tensor, points: Tensor, template: Tensor, state: Tensor) -> Tensor:
        warped = self.warp(points, state)
        if not in_frame(warped, frame):
            raise TrackingError("initial warp is outside the image")

        for _ in range(self.max_iters):
            try:
                state = self.step(frame, points, template, state, warped)
            except torch.linalg.LinAlgError as exc:
                raise TrackingError("could not solve the motion update") from exc
            updated = self.warp(points, state)
            if not in_frame(updated, frame):
                raise TrackingError("invalid step: tracked points left the image")

            # A homography can fix all three triangle vertices yet move the interior.
            if (updated - warped).square().sum(dim=1).mean() < self.epsilon**2:
                break
            warped = updated
        return state
