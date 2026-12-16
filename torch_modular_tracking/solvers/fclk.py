import torch

from ..ops.sampling import sample_with_gradient
from .base import BaseSM


class FCLK(BaseSM):
    """Forward compositional Lucas–Kanade."""

    def step(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
        warped: torch.Tensor,
    ) -> torch.Tensor:
        """Fit a local warp using the current image and compose it on the right."""
        current, gradient = sample_with_gradient(frame, warped)
        pixel_jacobian = self.compositional_pixels(points, state, gradient)
        residual, jacobian = self.appearance.linearize(template, current, pixel_jacobian)

        delta = self.solve(residual, jacobian)
        return self.warp.compositional_update(state, delta)
