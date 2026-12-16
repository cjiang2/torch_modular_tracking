from .base import Solver, image_jacobian, solve


class FALK(Solver):
    """Forward additive Lucas–Kanade."""

    def step(self, points, state, template, current, gradient):
        J_warp = self.warp.jacobian(points, state)
        J_image = image_jacobian(gradient, J_warp)
        residual, J_residual = self.appearance.linearize(template, current, J_image)
        delta = solve(J_residual, -residual)
        return state + delta
