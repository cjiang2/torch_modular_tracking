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


def jacfwd(residual, template, current, J_image):
    """Differentiate r(T, C + J_image @ delta) at zero, returning r and its motion Jacobian."""

    def perturbed(delta):
        pixels = current + J_image @ delta
        r = residual(template, pixels).flatten()
        return r, r  # has_aux keeps the residual from the same evaluation.

    with _forward_ad():
        zero = J_image.new_zeros(J_image.shape[-1])
        J, r = torch.func.jacfwd(perturbed, has_aux=True)(zero)
    # Python float constants can promote scalar tangents to float64 in forward AD.
    return r, J.to(r)


def fast_jacfwd(residual, template, current, J_image):
    """Compute the same (r, J) by passing each column of J_image directly through r."""

    def error(pixels):
        return residual(template, pixels).flatten()

    def column(direction):
        return torch.func.jvp(error, (current,), (direction,))

    # All directions share the same residual. Stack only the derivatives.
    with _forward_ad():
        r, J = torch.vmap(column, in_dims=-1, out_dims=(None, -1))(J_image)
    return r, J.to(r)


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
    Optionally provide local_system(template, current, J_image) for an analytical
    Jacobian. Other objectives define forward() and their own local_system().
    """

    # Opt in only when ICLK and ESM can reuse the derivative at a perfect match.
    reuse_template_jacobian = False
    local_system = None

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        residual = self.residual(template, current)
        return 0.5 * residual.square().sum()

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        """Return signed errors before squaring and summing. The solver flattens them."""
        raise NotImplementedError
