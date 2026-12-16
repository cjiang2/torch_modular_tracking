from ..ops.sampling import sample_with_gradient
from .base import BaseSM


class FALK(BaseSM):
    """Forward additive LK: differentiate the current image at the current pose."""

    def step(self, frame, points, template, state, warped):
        current, gradient = sample_with_gradient(frame, warped)
        pixels = self.warp.pixel_jacobian(points, state, gradient)
        residual, jacobian = self.appearance.linearize(template, current, pixels)
        return self.warp.additive_update(state, self.solve(residual, jacobian))
