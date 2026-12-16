from ..warps import Homography
from .base import Solver, image_jacobian, solve


class ESM(Solver):
    """Mean-Jacobian ESM, optionally using Benhimane & Malis's SL(3) step."""

    needs_template_gradient = True

    def __init__(self, appearance, warp, *, exponential: bool = False, **kwargs):
        super().__init__(appearance, warp, **kwargs)
        if not isinstance(exponential, bool):
            raise ValueError("exponential must be a boolean")
        if exponential and not isinstance(warp, Homography):
            raise ValueError("exponential ESM requires a homography")
        self.exponential = exponential

    def _cache_derivatives(self, X, template, gradient_T):
        J_identity, J_image_T, J_residual_T = self._template_jacobians(X, template, gradient_T)
        self.register_buffer("J_identity", J_identity, persistent=False)
        self.register_buffer("J_residual_T", J_residual_T, persistent=False)
        self.register_buffer("J_image_T", J_image_T if J_residual_T is None else None, persistent=False)

    def step(self, points, state, template, current, gradient):
        J_warp = self.warp.right_jacobian(points, state, self.J_identity)
        J_image = image_jacobian(gradient, J_warp)

        if self.J_residual_T is not None:
            residual, J_residual = self.appearance.linearize(template, current, J_image)
            J_esm = 0.5 * (self.J_residual_T + J_residual)
        else:
            # Pair-dependent weights must apply to both image derivatives equally.
            J_mean = 0.5 * (self.J_image_T + J_image)
            residual, J_esm = self.appearance.linearize(template, current, J_mean)

        delta = solve(J_esm, -residual)
        if self.exponential:
            return self.warp.compose_exp(state, delta)
        return self.warp.compose(state, delta)
