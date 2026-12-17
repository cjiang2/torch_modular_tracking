import torch

from .base import Solver, balanced_qr, solve


class ICLK(Solver):
    """Inverse compositional Lucas–Kanade."""

    needs_template_gradient = True
    needs_current_gradient = False

    def _reference_derivatives(self, X, template, gradient_T):
        _, J_image_T, J_residual_T = self._template_jacobians(X, template, gradient_T)
        if J_residual_T is None:
            return {"J_image_T": J_image_T}
        # J = QR → J⁺ = R⁻¹Qᵀ. Only a matrix-vector product remains per step.
        Q, R = balanced_qr(J_residual_T)
        gain = torch.linalg.solve_triangular(R, Q.T, upper=True)
        return {"gain": gain}

    def step(self, points, state, reference, current, gradient):
        # The template moves: minimize ‖r − J_residual delta‖².
        template = reference["template"]
        if "gain" in reference:
            residual = self.appearance.residual(template, current).flatten()
            delta = reference["gain"] @ residual
        else:
            residual, J_residual = self.appearance.local_system(template, current, reference["J_image_T"])
            delta = solve(J_residual, residual)
        return self.warp.compose(state, self.warp.inverse(delta))
