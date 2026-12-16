import torch
from torch import Tensor

from .base import Warp, rows


class Affine(Warp):
    r"""Affine warp with state $p = (t_x, t_y, a_{00}, a_{01}, a_{10}, a_{11})$.

    $$
    H(p) = \begin{bmatrix}
        1 + a_{00} & a_{01}     & t_x \\
        a_{10}     & 1 + a_{11} & t_y \\
        0          & 0          & 1
    \end{bmatrix}
    $$
    """

    dof = 6

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = super().to_matrix(state)
        matrix[:2, :2] += state[2:].reshape(2, 2)
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        delta = matrix[:2, :2] - torch.eye(2, device=matrix.device, dtype=matrix.dtype)
        return torch.cat((matrix[:2, 2], delta.flatten()))

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        x, y = points.T
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        return rows(
            (one, zero, x, y, zero, zero),
            (zero, one, zero, zero, x, y),
        )
