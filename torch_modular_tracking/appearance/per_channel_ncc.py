from torch import Tensor

from .ncc import NCC


class PerChannelNCC(NCC):
    r"""Mean NCC distance over independently normalized, interleaved channels.

    $$
    d(T,C) = \frac{1}{K}\sum_{k=1}^K (1 - \hat T_k^\top \hat C_k).
    $$
    """

    def __init__(self, channels: int = 3):
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.channels = channels

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        k = self.channels
        return super().compute_mat(template.view(-1, k), current.view(-1, k)) / k

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        k = self.channels
        if pixel_jacobian is not None:
            pixel_jacobian = pixel_jacobian.unflatten(0, (-1, k))
        residual, jacobian = super().linearize(
            template.view(-1, k), current.view(-1, k), pixel_jacobian,
            template_gradient=template_gradient,
        )
        if jacobian is not None:
            jacobian = jacobian.flatten(0, 1) / k**0.5
        return residual.flatten() / k**0.5, jacobian
