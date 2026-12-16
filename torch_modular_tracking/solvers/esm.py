import torch

from ..ops.sampling import sample_with_gradient
from ..warps import Homography
from .base import BaseSM


class ESM(BaseSM):
    """Mean-Jacobian ESM, optionally using Benhimane & Malis's SL(3) step."""

    template_jacobian: torch.Tensor

    def __init__(self, appearance, warp, *, exponential: bool = False, **kwargs):
        super().__init__(appearance, warp, **kwargs)
        if not isinstance(exponential, bool):
            raise ValueError("exponential must be a boolean")
        if exponential and not isinstance(warp, Homography):
            raise ValueError("exponential ESM requires a homography")
        self.exponential = exponential

    def prepare(self, frame: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Cache the template derivative, the fixed half of the ESM average."""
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
        # Subtract the signed template derivative so both describe the same motion.
        if self.appearance.reweight:
            mean_pixels = 0.5 * (pixel_jacobian - self.template_jacobian)
            residual, mean_jacobian = self.appearance.linearize(template, current, mean_pixels)
        else:
            residual, current_jacobian = self.appearance.linearize(template, current, pixel_jacobian)
            mean_jacobian = 0.5 * (current_jacobian - self.template_jacobian)
        delta = self.solve(residual, mean_jacobian)
        if self.exponential:
            return self.warp.exponential_update(state, delta)
        return self.warp.compositional_update(state, delta)
