import torch

from ..ops.sampling import sample_with_gradient
from .base import BaseSM


class FALK(BaseSM):
    """Forward additive Lucas–Kanade."""

    def step(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
        warped: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiate at the current pose and add the fitted parameter change."""
        current, gradient = sample_with_gradient(frame, warped)
        pixel_jacobian = self.warp.pixel_jacobian(points, state, gradient)
        residual, jacobian = self.appearance.linearize(template, current, pixel_jacobian)

        delta = self.solve(residual, jacobian)
        return self.warp.additive_update(state, delta)
