import torch
from torch import Tensor

from .base import Warp, rows


class Isometry(Warp):
    r"""Rigid motion with state $p = (t_x, t_y, \theta)$, angle in radians.

    $$
    H(p) = \begin{bmatrix}
        \cos\theta & -\sin\theta & t_x \\
        \sin\theta &  \cos\theta & t_y \\
        0 & 0 & 1
    \end{bmatrix}
    $$
    """

    dof = 3

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = super().to_matrix(state)
        theta = state[2]
        c, s = theta.cos(), theta.sin()
        matrix[:2, :2] = torch.stack((c, -s, s, c)).reshape(2, 2)
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        theta = torch.atan2(matrix[1, 0], matrix[0, 0])
        return torch.stack((matrix[0, 2], matrix[1, 2], theta))

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        # The angle derivative is perpendicular to the rotated, untranslated point.
        rx, ry = (points @ self.spatial_jacobian(points, state).T).T
        one, zero = torch.ones_like(rx), torch.zeros_like(rx)
        return rows((one, zero, -ry), (zero, one, rx))
