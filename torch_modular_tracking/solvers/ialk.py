import torch

from ..appearance import NCC
from .base import Solver, solve


class IALK(Solver):
    """Inverse additive Lucas–Kanade."""

    needs_template_gradient = True
    needs_current_gradient = False

    def _reference_derivatives(self, X, template, gradient_T):
        return {"template_gradient": gradient_T}

    def step(self, points, state, reference, current, gradient):
        # T(x) ≈ I(W(x)): solve ∇I (∂W/∂x) = ∇T for the row gradients.
        template = reference["template"]
        gradient_T = reference["template_gradient"]
        spatial = self.warp.spatial_jacobian(points, state)
        # A shared spatial matrix lets us solve all rows at once.
        source = gradient_T.flatten(0, 1) if spatial.ndim == 2 else gradient_T
        gradient = torch.linalg.solve(spatial, source, left=False).reshape_as(gradient_T)

        J_warp = self.warp.jacobian(points, state)
        J_image = gradient @ J_warp
        if isinstance(self.appearance, NCC):
            # Spatial transport leaves the gradient in template intensity units.
            gain = self.appearance.contrast_ratio(template, current)
            J_image = J_image * gain[:, None]
        residual, J_residual = self.appearance.local_system(template, current, J_image)
        delta = solve(J_residual, -residual)
        return state + delta
