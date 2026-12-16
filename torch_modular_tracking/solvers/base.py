from math import isfinite

import torch
from torch import Tensor, nn

from ..appearance import Appearance
from ..errors import TrackingError
from ..ops.projective import shift_origin
from ..ops.sampling import in_frame, sample, sample_with_gradient
from ..warps import Homography, Warp


def image_jacobian(gradient: Tensor, J_warp: Tensor) -> Tensor:
    """(N, K, 2) @ (N, 2, D) → (N*K, D), in the sampler's point-major order."""
    return (gradient @ J_warp).flatten(0, 1)


def balanced_qr(J: Tensor) -> tuple[Tensor, Tensor]:
    """Factor J = QR, rejecting regions that cannot constrain all motion parameters."""
    samples, dof = J.shape
    # Translation and perspective columns can differ by orders of magnitude.
    # Balance them for QR and the rank check, then restore their units in R.
    norms = J.norm(dim=0)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise TrackingError("singular or invalid image gradients in the tracked region")
    Q, R = torch.linalg.qr(J / norms)
    # Interpolation roundoff accumulates across samples, not just the rows of R.
    rtol = max(samples**0.5, dof) * torch.finfo(R.dtype).eps
    if torch.linalg.matrix_rank(R, rtol=rtol) < dof:
        raise TrackingError("the tracked region cannot constrain this motion")
    return Q, R * norms


def solve(J: Tensor, b: Tensor) -> Tensor:
    """Minimize ‖J δ − b‖² via R δ = Qᵀ b without forming JᵀJ."""
    Q, R = balanced_qr(J)
    rhs = Q.T @ b
    return torch.linalg.solve_triangular(R, rhs[:, None], upper=True).squeeze(1)


class Solver(nn.Module):
    """Align a fixed template to a grayscale or RGB frame by refining the warp state.

    N reference points give N*K scalar observations, interleaved by point.
    All K channels at one point share the same geometric derivative.

    Homographies use the mean reference point as the solver origin by default.
    Set center_target=False to solve directly in image coordinates.

    Stop after max_iters steps or when the RMS motion of the samples falls below
    epsilon pixels. Set epsilon to zero to run a fixed number of steps.
    """

    needs_template_gradient = False
    needs_current_gradient = True

    def __init__(
        self,
        appearance: Appearance,
        warp: Warp,
        *,
        max_iters: int = 30,
        epsilon: float = 0.01,
        center_target: bool = True,
    ) -> None:
        super().__init__()
        if type(max_iters) is not int or max_iters < 1:
            raise ValueError("max_iters must be a positive integer")
        if type(epsilon) not in (float, int) or not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be a nonnegative finite pixel distance")
        if not isinstance(center_target, bool):
            raise ValueError("center_target must be a boolean")
        self.appearance = appearance
        self.warp = warp
        self.max_iters = max_iters
        self.epsilon = epsilon
        self.center_target = center_target
        self.register_buffer("center", None, persistent=False)

    def prepare_template(self, frame: Tensor, points: Tensor) -> Tensor:
        """Sample in image pixels, then differentiate in the solver coordinates X."""
        if self.needs_template_gradient:
            template, gradient_T = sample_with_gradient(frame, points)
        else:
            template, gradient_T = sample(frame, points), None

        center = None
        if self.center_target and isinstance(self.warp, Homography):
            center = points.mean(dim=0)
        X = points if center is None else points - center
        self._cache_derivatives(X, template, gradient_T)
        self.center = center
        return template

    def _cache_derivatives(self, X: Tensor, template: Tensor, gradient_T: Tensor | None) -> None:
        """Keep the fixed terms of this solver's step. FALK needs none."""

    def _template_jacobians(self, X: Tensor, template: Tensor, gradient_T: Tensor):
        """Propagate a compositional increment at identity as far as the template allows."""
        J_identity = self.warp.jacobian(X, self.warp.identity(X))
        J_image_T = image_jacobian(gradient_T, J_identity)
        J_residual_T = self.appearance.template_jacobian(template, J_image_T)
        return J_identity, J_image_T, J_residual_T

    def step(
        self, points: Tensor, state: Tensor, template: Tensor, current: Tensor, gradient: Tensor | None
    ) -> Tensor:
        """Refine the pixel motion using the current samples."""
        raise NotImplementedError

    def forward(self, frame: Tensor, points: Tensor, template: Tensor, state: Tensor) -> Tensor:
        """Refine the starting pixel pose against the fixed template."""
        center = self.center
        X = points if center is None else points - center
        if center is not None:
            H = self.warp.to_matrix(state)
            pose = self.warp.from_matrix(shift_origin(H, center))
        else:
            pose = state

        def pixels(p: Tensor) -> Tensor:
            warped = self.warp(X, p)
            # Add the displacement to the original pixels so identity stays exact at borders.
            return warped if center is None else points + (warped - X)

        warped_points = pixels(pose)
        if not in_frame(warped_points, frame):
            raise TrackingError("initial warp is outside the image")

        for _ in range(self.max_iters):
            if self.needs_current_gradient:
                current, gradient = sample_with_gradient(frame, warped_points)
            else:
                current, gradient = sample(frame, warped_points), None

            try:
                pose = self.step(X, pose, template, current, gradient)
            except torch.linalg.LinAlgError as exc:
                raise TrackingError("could not solve the motion update") from exc

            updated_points = pixels(pose)
            if not in_frame(updated_points, frame):
                raise TrackingError("invalid step: tracked points left the image")

            # A homography can fix all three triangle vertices yet move the interior.
            # Compare mean squared motion over the entire grid to the squared tolerance.
            if self.epsilon:
                displacement = updated_points - warped_points
                if displacement.square().sum(dim=1).mean() < self.epsilon**2:
                    break
            warped_points = updated_points

        if center is None:
            return pose
        H_centered = self.warp.to_matrix(pose)
        return self.warp.from_matrix(shift_origin(H_centered, -center))
