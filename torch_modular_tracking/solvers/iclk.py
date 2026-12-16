import torch

from ..ops.sampling import sample
from .base import BaseSM


class ICLK(BaseSM):
    """Inverse compositional Lucas–Kanade."""

    template_pinv: torch.Tensor

    def prepare(self, frame: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Cache the (D, N) pseudoinverse of the fixed template Jacobian."""
        template, jacobian = self.template_linearization(frame, points)
        q, r = self.factor(jacobian)
        # With J = QR, solve R J⁺ = Qᵀ once. Each step then needs only J⁺ times a vector.
        pinv = torch.linalg.solve_triangular(r, q.T, upper=True)
        self.register_buffer("template_pinv", pinv, persistent=False)
        return template

    def step(
        self,
        frame: torch.Tensor,
        points: torch.Tensor,
        template: torch.Tensor,
        state: torch.Tensor,
        warped: torch.Tensor,
    ) -> torch.Tensor:
        """Fit motion on the template side using the cached pseudoinverse."""
        current = sample(frame, warped)
        residual, _ = self.appearance.linearize(template, current)
        delta = -(self.template_pinv @ residual)

        # The increment moved the template, so the current warp needs its inverse.
        inverse_delta = self.warp.inverse(delta)
        return self.warp.compositional_update(state, inverse_delta)
