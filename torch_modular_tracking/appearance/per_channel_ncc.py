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
