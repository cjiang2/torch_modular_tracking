import torch

from ..ops.sampling import sample, sample_with_gradient
from .base import BaseSM


class IALK(BaseSM):
    """Inverse additive LK: estimate the current gradient from the template."""

    def prepare(self, frame, points):
        template, gradient = sample_with_gradient(frame, points)
        self.register_buffer("template_gradient", gradient, persistent=False)
        return template

    def step(self, frame, points, template, state, warped):
        current = sample(frame, warped)
        # Near alignment, ∇T ≈ ∇I(W(x)) dW/dx. Undo that spatial derivative.
        spatial = self.warp.spatial_jacobian(points, state)
        gradient = torch.linalg.solve(spatial.mT, self.template_gradient[..., None]).squeeze(-1)
        pixels = self.warp.pixel_jacobian(points, state, gradient)
        residual, jacobian = self.appearance.linearize(template, current, pixels, template_gradient=True)
        return self.warp.additive_update(state, self.solve(residual, jacobian))
