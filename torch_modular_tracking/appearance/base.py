from torch import Tensor, nn


class Appearance(nn.Module):
    """A scalar objective and its local least-squares system for aligned patches."""

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        if template.ndim != 1 or template.shape != current.shape or template.numel() == 0:
            raise ValueError("template and current must be nonempty vectors of the same shape")

        distance = self.cost(template, current)
        if not isinstance(distance, Tensor) or distance.ndim != 0:
            raise ValueError("cost must return a scalar tensor")
        return distance

    def cost(self, template: Tensor, current: Tensor) -> Tensor:
        """Exact for residual models. Local quadratic approximations override this."""
        residual, _ = self.linearize(template, current)
        return 0.5 * residual.square().sum()

    def template_jacobian(self, template: Tensor, J_image_T: Tensor) -> Tensor | None:
        """Forward residual derivative at a match, or None if the current patch is needed."""
        return None

    def linearize(
        self, template: Tensor, current: Tensor, J_image: Tensor | None = None, *, template_units: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """Return residuals (M,) and their propagated Jacobian (M, D), if requested.

        J_image has one row per intensity, but M can differ (e.g. histogram bins).
        template_units means J_image was transported from the reference image.
        Only contrast normalization needs to distinguish the two intensity scales.
        """
        raise NotImplementedError
