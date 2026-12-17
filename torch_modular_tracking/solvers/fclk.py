from .base import Solver, solve


class FCLK(Solver):
    """Forward compositional Lucas–Kanade."""

    def _reference_derivatives(self, X, template, gradient_T):
        J_identity = self.warp.jacobian(X, self.warp.identity(X))
        return {"J_identity": J_identity}

    def step(self, points, state, reference, current, gradient):
        J_warp = self.warp.right_jacobian(points, state, reference["J_identity"])
        J_image = gradient @ J_warp
        residual, J_residual = self.appearance.local_system(reference["template"], current, J_image)
        delta = solve(J_residual, -residual)
        return self.warp.compose(state, delta)
