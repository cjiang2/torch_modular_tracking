from torch import Tensor

from .ncc import NCC


class ZNCC(NCC):
    r"""Half squared error after standardizing each patch to unit population variance.

    $$
    d(T,C) = \tfrac12 \|z(C) - z(T)\|^2 = N\, d_{\mathrm{NCC}}(T,C).
    $$
    """

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        return len(template) * super().compute_mat(template, current)

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        residual, jacobian = super().linearize(
            template, current, pixel_jacobian, template_gradient=template_gradient
        )
        scale = len(template) ** 0.5
        return scale * residual, None if jacobian is None else scale * jacobian
