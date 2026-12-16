import torch

from .base import Solver, balanced_qr, solve


class ICLK(Solver):
    """Inverse compositional Lucas–Kanade."""

    needs_template_gradient = True
    needs_current_gradient = False

    def _cache_derivatives(self, X, template, gradient_T):
        _, J_image_T, J_residual_T = self._template_jacobians(X, template, gradient_T)
        gain = None
        if J_residual_T is not None:
            # J = QR → J⁺ = R⁻¹Qᵀ. Only a matrix-vector product remains per step.
            Q, R = balanced_qr(J_residual_T)
            gain = torch.linalg.solve_triangular(R, Q.T, upper=True)
            J_image_T = None
        self.register_buffer("gain", gain, persistent=False)
        self.register_buffer("J_image_T", J_image_T, persistent=False)

    def step(self, points, state, template, current, gradient):
        # The template moves: minimize ‖r − J_residual delta‖².
        if self.gain is not None:
            residual, _ = self.appearance.linearize(template, current)
            delta = self.gain @ residual
        else:
            residual, J_residual = self.appearance.linearize(template, current, self.J_image_T)
            delta = solve(J_residual, residual)
        return self.warp.compose(state, self.warp.inverse(delta))
