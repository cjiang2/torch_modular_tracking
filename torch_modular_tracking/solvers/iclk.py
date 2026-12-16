import torch

from ..ops.sampling import sample
from .base import BaseSM


class ICLK(BaseSM):
    """Inverse compositional LK: the template-side least-squares map is fixed."""

    def prepare(self, frame, points):
        template, jacobian = self.template_linearization(frame, points)
        q, r = self.factor(jacobian)
        # Cache J⁺ = R⁻¹ Qᵀ, so each subsequent solve is a matrix-vector product.
        pinv = torch.linalg.solve_triangular(r, q.T, upper=True)
        self.register_buffer("template_pinv", pinv, persistent=False)
        return template

    def step(self, frame, points, template, state, warped):
        residual, _ = self.appearance.linearize(template, sample(frame, warped))
        delta = -(self.template_pinv @ residual)
        # The solved increment moved the template, so apply its inverse.
        return self.warp.compose(state, self.warp.inverse(delta))
