from ..ops.sampling import sample_with_gradient
from .base import BaseSM


class FCLK(BaseSM):
    """Forward compositional LK: solve for a local increment at identity."""

    def step(self, frame, points, template, state, warped):
        current, gradient = sample_with_gradient(frame, warped)
        pixels = self.compositional_pixels(points, state, gradient)
        residual, jacobian = self.appearance.linearize(template, current, pixels)
        return self.warp.compose(state, self.solve(residual, jacobian))
