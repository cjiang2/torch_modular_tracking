from contextlib import contextmanager

import torch
from torch import Tensor, nn


@contextmanager
def _forward_ad():
    # Some PyTorch versions disable forward AD in inference mode. Allow JVPs
    # during tracking without recording a reverse-mode graph for update().
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield


def jacobian_rows(J: Tensor) -> Tensor:
    """Combine sites and channels into rows, keeping one column per parameter."""
    return J.reshape(-1, J.shape[-1])


def check_patches(template: Tensor, current: Tensor) -> None:
    """Require aligned samples so the loss cannot broadcast one patch over the other."""
    if template.ndim not in (1, 2) or template.shape != current.shape or template.numel() == 0:
        raise ValueError("template and current must be nonempty patches of the same shape")


class Appearance(nn.Module):
    """Compare aligned (N, C) patches. A vector is shorthand for a single channel.

    Define residual() for a least-squares loss with automatic differentiation.
    Override local_system() for an analytical Jacobian. Other objectives
    define forward() and their own local_system().
    """

    # ICLK and ESM use the current pair unless the template side is
    # linearized at a perfect match (current = template).
    template_linearization = "per_pair"

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        residual = self.residual(template, current)
        return 0.5 * residual.square().sum()

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        """Return signed errors before squaring and summing."""
        raise NotImplementedError

    def local_system(self, template: Tensor, current: Tensor, J_image: Tensor) -> tuple[Tensor, Tensor]:
        """Return r and A for ½‖r + Aδ‖², with A = (∂r/∂current) J_image."""
        def error(pixels):
            return self.residual(template, pixels).flatten()

        def column(direction):
            return torch.func.jvp(error, (current,), (direction,))

        # All motion directions share the same residual. Stack only the derivatives.
        with _forward_ad():
            r, A = torch.vmap(column, in_dims=-1, out_dims=(None, -1))(J_image)
        # Python constants can promote scalar tangents to float64 in forward AD.
        return r, A.to(r)
