import torch
from torch import Tensor

from .base import Warp, rows


class Similitude(Warp):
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

    dof = 4

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = super().to_matrix(state)
        a, b = state[2:]
        matrix[:2, :2] += torch.stack((a, -b, b, a)).reshape(2, 2)
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1, matrix[1, 0]))

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        x, y = points.T
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        return rows((one, zero, x, -y), (zero, one, y, x))
