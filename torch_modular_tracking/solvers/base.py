from math import isfinite

import torch

from ..appearance import BaseAM
from ..errors import TrackingError
from ..ops.sampling import in_frame, sample, sample_with_gradient
from ..warps import BaseSSM


class BaseSM(torch.nn.Module):
    """Align a fixed template to a grayscale or RGB frame by refining the warp state.

    N reference points give N*C scalar observations, interleaved by point.
    All channels share the same D warp parameters and (N*C, D) pixel Jacobian.

    Stop after max_iters steps or when the RMS motion of the samples falls below
    epsilon pixels. Set epsilon to zero to run a fixed number of steps.
    """

    def __init__(
        self,
        appearance: BaseAM,
        warp: BaseSSM,
        *,
        max_iters: int = 30,
        epsilon: float = 0.01,
    ) -> None:
        super().__init__()
        if type(max_iters) is not int or max_iters < 1:
            raise ValueError("max_iters must be a positive integer")
        if type(epsilon) not in (float, int) or not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be a nonnegative finite pixel distance")
        self.appearance = appearance
        self.warp = warp
        self.max_iters = max_iters
        self.epsilon = epsilon

    def prepare(self, frame: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Sample the reference frame once, before tracking subsequent frames."""
        return sample(frame, points)

    @staticmethod
    def _repeat_points_per_channel(frame: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Repeat each (x, y) once per channel in the sampler's R1, G1, B1, R2, ... order."""
        channels = frame.shape[0]
        return points if channels == 1 else points.repeat_interleave(channels, dim=0)

    def template_linearization(
        self, frame: torch.Tensor, points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cache the template derivative up to the first pair-dependent operation."""
        template, gradient = sample_with_gradient(frame, points)
        identity = self.warp.identity(points)
        observation_points = self._repeat_points_per_channel(frame, points)
        pixel_jacobian = self.warp.pixel_jacobian(observation_points, identity, gradient)

        # Moving the template rather than the current patch reverses the sign.
        if self.appearance.reweight:
            return template, -pixel_jacobian
        _, jacobian = self.appearance.linearize(template, template, pixel_jacobian)
        return template, -jacobian

    def compositional_pixels(
        self, points: torch.Tensor, state: torch.Tensor, gradient: torch.Tensor
    ) -> torch.Tensor:
        """Differentiate sampled intensities for a local increment at identity."""
        # In W_state(W_delta(x)), the increment acts on reference points first.
        # Apply the chain rule to express the image gradient in that frame.
        spatial_jacobian = self.warp.spatial_jacobian(points, state)
        reference_gradient = (gradient[:, None, :] @ spatial_jacobian).squeeze(1)
        identity = self.warp.identity(points)
        return self.warp.pixel_jacobian(points, identity, reference_gradient)

    @staticmethod
    def factor(jacobian: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Factor J = QR, rejecting regions that cannot constrain all D parameters."""
        num_samples, num_params = jacobian.shape

        # Translation and perspective columns can differ by many orders of
        # magnitude. Balance them for QR, then restore their units in R.
        column_norms = jacobian.norm(dim=0)
        if not (torch.isfinite(column_norms) & (column_norms > 0)).all():
            raise TrackingError("singular or invalid image gradients in the tracked region")
        q, r = torch.linalg.qr(jacobian / column_norms)

        # Account for interpolation roundoff across N samples, not just D rows of R.
        rtol = max(num_samples**0.5, num_params) * torch.finfo(r.dtype).eps
        if torch.linalg.matrix_rank(r, rtol=rtol) < num_params:
            raise TrackingError("the tracked region cannot constrain this motion")
        return q, r * column_norms

    def solve(self, residual: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        """Find the D-parameter increment minimizing ‖residual + J delta‖²."""
        # With J = QR, solve R delta = −Qᵀ residual. Forming JᵀJ instead
        # would square the condition number and amplify numerical errors.
        q, r = self.factor(jacobian)
        rhs = -(q.T @ residual)
        return torch.linalg.solve_triangular(r, rhs[:, None], upper=True).squeeze(1)

    def step(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
        warped: torch.Tensor,
    ) -> torch.Tensor:
        """Use N*C reference points for derivatives and N warped sites for sampling."""
        raise NotImplementedError

    def forward(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Refine the starting state for one frame, keeping the reference points fixed."""
        warped = self.warp(points, state)
        if not in_frame(warped, frame):
            raise TrackingError("initial warp is outside the image")

        # Expand only the Jacobian rows. Sample and measure motion once per site.
        observation_points = self._repeat_points_per_channel(frame, points)
        for _ in range(self.max_iters):
            try:
                state = self.step(frame, observation_points, template, state, warped)
            except torch.linalg.LinAlgError as exc:
                raise TrackingError("could not solve the motion update") from exc

            updated_points = self.warp(points, state)
            if not in_frame(updated_points, frame):
                raise TrackingError("invalid step: tracked points left the image")

            # A homography can fix all three triangle vertices yet move the interior.
            # Compare mean squared motion over the entire grid to the squared tolerance.
            displacement = updated_points - warped
            mean_squared_motion = displacement.square().sum(dim=1).mean()
            if mean_squared_motion < self.epsilon**2:
                break
            warped = updated_points
        return state
