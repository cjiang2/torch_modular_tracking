import torch

from ..ops.sampling import sample, sample_with_gradient
from .base import BaseSM


class IALK(BaseSM):
    """Inverse additive Lucas–Kanade."""

    template_gradient: torch.Tensor

    def prepare(self, frame: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Cache the (N, 2) template gradients so each step only samples intensities."""
        template, gradient = sample_with_gradient(frame, points)
        self.register_buffer("template_gradient", gradient, persistent=False)
        return template

    def step(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
        warped: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate the current image gradient from the template and add the increment."""
        current = sample(frame, warped)

        # Near alignment T(x) ≈ I(W(x)). For column gradients the chain rule
        # gives (dW/dx)ᵀ ∇I ≈ ∇T, which we solve at each sample.
        spatial_jacobian = self.warp.spatial_jacobian(points, state)
        gradient = torch.linalg.solve(spatial_jacobian.mT, self.template_gradient[..., None])
        pixel_jacobian = self.warp.pixel_jacobian(points, state, gradient.squeeze(-1))

        # The estimated gradient still uses the template's intensity scale.
        residual, jacobian = self.appearance.linearize(
            template, current, pixel_jacobian, template_gradient=True
        )
        delta = self.solve(residual, jacobian)
        return self.warp.additive_update(state, delta)
