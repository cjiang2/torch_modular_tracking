import torch
from torch import Tensor

from .base import BaseSSM


class Affine(BaseSSM):
    r"""Affine warp with state $p = (t_x, t_y, a_{00}, a_{01}, a_{10}, a_{11})$.

    $$
    H(p) = \begin{bmatrix}
        1 + a_{00} & a_{01}     & t_x \\
        a_{10}     & 1 + a_{11} & t_y \\
        0          & 0          & 1
    \end{bmatrix}
    $$
    """

    size = 6

    def state_to_matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[:2, :2] += state[2:].reshape(2, 2)
        matrix[:2, 2] = state[:2]
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        delta = matrix[:2, :2] - torch.eye(2, device=matrix.device, dtype=matrix.dtype)
        return torch.cat((matrix[:2, 2], delta.flatten()))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        x, y = points.T
        gx, gy = gradient.T
        return torch.stack((gx, gy, gx * x, gx * y, gy * x, gy * y), 1)
