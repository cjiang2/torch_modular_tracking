import torch

from .base import Solver, image_jacobian, solve


class IALK(Solver):
    """Inverse additive Lucas–Kanade."""

    needs_template_gradient = True
    needs_current_gradient = False

    def _cache_derivatives(self, X, template, gradient_T):
        self.register_buffer("template_gradient", gradient_T, persistent=False)

    def step(self, points, state, template, current, gradient):
        # T(x) ≈ I(W(x)): solve ∇I (∂W/∂x) = ∇T for the row gradients.
        spatial = self.warp.spatial_jacobian(points, state)
        source = self.template_gradient
        if spatial.ndim == 2:  # One matrix for the whole patch: solve all rows at once.
            source = source.flatten(0, 1)
        gradient = torch.linalg.solve(spatial, source, left=False).reshape_as(self.template_gradient)

        J_warp = self.warp.jacobian(points, state)
        J_image = image_jacobian(gradient, J_warp)
        residual, J_residual = self.appearance.linearize(template, current, J_image, template_units=True)
        delta = solve(J_residual, -residual)
        return state + delta
