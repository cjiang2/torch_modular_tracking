from .ncc import NCC


class PerChannelNCC(NCC):
    r"""Mean NCC distance over independently normalized channels.

    $$
    d(T,C) = \frac{1}{K}\sum_{k=1}^K (1 - \hat T_k^\top \hat C_k).
    $$
    """

    def _columns(self, pixels):
        """Keep one column per channel, including a single grayscale column."""
        return pixels[:, None] if pixels.ndim == 1 else pixels
