from .base import Solver, image_jacobian, solve


class FCLK(Solver):
    """Forward compositional Lucas–Kanade."""

    def _cache_derivatives(self, X, template, gradient_T):
        J_identity = self.warp.jacobian(X, self.warp.identity(X))
        self.register_buffer("J_identity", J_identity, persistent=False)

    def step(self, points, state, template, current, gradient):
        J_warp = self.warp.right_jacobian(points, state, self.J_identity)
        J_image = image_jacobian(gradient, J_warp)
        residual, J_residual = self.appearance.linearize(template, current, J_image)
        delta = solve(J_residual, -residual)
        return self.warp.compose(state, delta)
