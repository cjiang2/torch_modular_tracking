from .ncc import NCC


class ZNCC(NCC):
    r"""Half squared error after standardizing each patch to unit population variance.

    $$
    d(T,C) = \tfrac12 \|z(C) - z(T)\|^2 = N\, d_{\mathrm{NCC}}(T,C).
    $$
    """

    def _scale(self, unit) -> float:
        return unit.numel()**0.5
