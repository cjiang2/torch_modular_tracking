from .base import Solver, solve


class FALK(Solver):
    """Forward additive Lucas–Kanade."""

    def step(self, points, state, reference, current, gradient):
        J_warp = self.warp.jacobian(points, state)
        J_image = gradient @ J_warp
        residual, J_residual = self.appearance.local_system(reference["template"], current, J_image)
        delta = solve(J_residual, -residual)
        return state + delta
