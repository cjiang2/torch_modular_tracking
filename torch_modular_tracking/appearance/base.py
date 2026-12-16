from torch import Tensor, nn


class BaseAM(nn.Module):
    """Compare one pair of aligned sample vectors and return a scalar distance."""

    # Apply pair-dependent weights to both sides of an inverse or ESM step.
    reweight = False

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        if template.ndim != 1 or template.shape != current.shape or template.numel() == 0:
            raise ValueError("template and current must be nonempty vectors of the same shape")

        distance = self.compute_mat(template, current)

        if not isinstance(distance, Tensor) or distance.ndim != 0:
            raise ValueError("compute_mat must return a scalar tensor")
        return distance

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        """Compute the model's distance, including any normalization and reduction."""
        raise NotImplementedError

    def linearize(self, template: Tensor, current: Tensor, pixel_jacobian: Tensor | None = None,
                  *, template_gradient=False) -> tuple[Tensor, Tensor | None]:
        """Return the local least-squares errors (M,) and Jacobian (M, D).

        M can differ from the number of samples, e.g. one row per histogram bin.
        Without pixel derivatives, return (errors, None) for solvers like ICLK.
        IALK estimates pixel changes from the template, in its intensity units.
        """
        raise NotImplementedError
