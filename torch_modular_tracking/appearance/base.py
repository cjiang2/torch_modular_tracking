from torch import Tensor, nn


class BaseAM(nn.Module):
    """A least-squares distance between two vectors of active samples."""

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        return 0.5 * self.residual(template, current).square().sum()

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        raise NotImplementedError

    def linearize(self, template: Tensor, current: Tensor, pixel_jacobian: Tensor,
                  *, template_gradient=False) -> tuple[Tensor, Tensor]:
        """Return r (N) and its current-side derivative J (N×D).

        IALK estimates pixel changes from the template, in its intensity units.
        """
        raise NotImplementedError
