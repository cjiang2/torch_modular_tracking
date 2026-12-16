from ..ops.sampling import sample_with_gradient
from .base import BaseSM


class ESM(BaseSM):
    """Efficient second-order minimization using the mean residual Jacobian."""

    def prepare(self, frame, points):
        template, jacobian = self.template_linearization(frame, points)
        self.register_buffer("template_jacobian", jacobian, persistent=False)
        return template

    def step(self, frame, points, template, state, warped):
        current, gradient = sample_with_gradient(frame, warped)
        pixels = self.compositional_pixels(points, state, gradient)
        residual, jacobian = self.appearance.linearize(template, current, pixels)
        # The template derivative already has a minus sign from the residual.
        mean = 0.5 * (jacobian - self.template_jacobian)
        return self.warp.compose(state, self.solve(residual, mean))
