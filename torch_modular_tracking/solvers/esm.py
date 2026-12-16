import torch

from ..ops.sampling import sample_with_gradient
from .base import BaseSM


class ESM(BaseSM):
    """Efficient second-order minimization (ESM)."""

    template_jacobian: torch.Tensor

    def prepare(self, frame: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Cache the (N, D) template derivative, the fixed half of the ESM average."""
        template, jacobian = self.template_linearization(frame, points)
        self.register_buffer("template_jacobian", jacobian, persistent=False)
        return template

    def step(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
        warped: torch.Tensor,
    ) -> torch.Tensor:
        """Fit a local warp using derivatives from both the current image and template."""
        current, gradient = sample_with_gradient(frame, warped)
        derivative = getattr(self.warp, "compositional_pixel_jacobian", self.compositional_pixels)
        pixel_jacobian = derivative(points, state, gradient)
        residual, current_jacobian = self.appearance.linearize(template, current, pixel_jacobian)

        # The template derivative has the opposite sign in the residual.
        # Subtract it so both derivatives describe the same direction of motion.
        mean_jacobian = 0.5 * (current_jacobian - self.template_jacobian)
        delta = self.solve(residual, mean_jacobian)
        return self.warp.compositional_update(state, delta)
