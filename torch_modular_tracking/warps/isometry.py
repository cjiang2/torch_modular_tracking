import torch
from torch import Tensor

from .base import BaseSSM


class Isometry(BaseSSM):
    r"""Rigid motion with state $p = (t_x, t_y, \theta)$, angle in radians.

    $$
    H(p) = \begin{bmatrix}
        \cos\theta & -\sin\theta & t_x \\
        \sin\theta &  \cos\theta & t_y \\
        0 & 0 & 1
    \end{bmatrix}
    $$
    """

    size = 3

    def state_to_matrix(self, state: Tensor) -> Tensor:
        tx, ty, theta = state
        c, s = theta.cos(), theta.sin()
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[0] = torch.stack((c, -s, tx))
        matrix[1] = torch.stack((s, c, ty))
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        theta = torch.atan2(matrix[1, 0], matrix[0, 0])
        return torch.stack((matrix[0, 2], matrix[1, 2], theta))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        # The angle derivative is perpendicular to the rotated, untranslated point.
        rx, ry = (points @ self.spatial_jacobian(points, state).T).T
        gx, gy = gradient.T
        return torch.stack((gx, gy, gy * rx - gx * ry), 1)
