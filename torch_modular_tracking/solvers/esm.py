from ..warps import Homography
from .base import Solver, solve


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

    def _reference_derivatives(self, X, template, gradient_T):
        J_identity, J_image_T, J_residual_T = self._template_jacobians(X, template, gradient_T)
        if J_residual_T is None:
            return {"J_identity": J_identity, "J_image_T": J_image_T}
        return {"J_identity": J_identity, "J_residual_T": J_residual_T}

    def step(self, points, state, reference, current, gradient):
        template = reference["template"]
        J_warp = self.warp.right_jacobian(points, state, reference["J_identity"])
        J_image = gradient @ J_warp

        if "J_residual_T" in reference:
            residual, J_residual = self.appearance.local_system(template, current, J_image)
            J_esm = 0.5 * (reference["J_residual_T"] + J_residual)
        else:
            # Pair-dependent weights must apply to both image derivatives equally.
            J_mean = 0.5 * (reference["J_image_T"] + J_image)
            residual, J_esm = self.appearance.local_system(template, current, J_mean)

        delta = solve(J_esm, -residual)
        if self.exponential:
            return self.warp.compose_exp(state, delta)
        return self.warp.compose(state, delta)
