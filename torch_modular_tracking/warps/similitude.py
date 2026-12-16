import torch
from torch import Tensor

from .base import BaseSSM


class Similitude(BaseSSM):
    r"""Translation, rotation and uniform scale with state $p = (t_x, t_y, a, b)$.

    $$
    H(p) = \begin{bmatrix}
        1 + a & -b    & t_x \\
        b     & 1 + a & t_y \\
        0     & 0     & 1
    \end{bmatrix}
    $$

    For scale $s$ and rotation $\theta$, $1 + a = s\cos\theta$ and $b = s\sin\theta$.
    """

    size = 4

    def state_to_matrix(self, state: Tensor) -> Tensor:
        tx, ty, a, b = state
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[0] = torch.stack((1 + a, -b, tx))
        matrix[1] = torch.stack((b, 1 + a, ty))
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1, matrix[1, 0]))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        x, y = points.T
        gx, gy = gradient.T
        # Scale and rotation directions at identity are (x, y) and (−y, x).
        return torch.stack((gx, gy, gx * x + gy * y, gy * x - gx * y), 1)
