import torch
from torch import Tensor

from .base import Warp


class Translation(Warp):
    r"""Translation by $p = (t_x, t_y)$ pixels relative to the first frame.

    $$
    H(p) = \begin{bmatrix}
        1 & 0 & t_x \\
        0 & 1 & t_y \\
        0 & 0 & 1
    \end{bmatrix}
    $$
    """

    dof = 2

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return matrix[:2, 2]

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        return points + state

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        identity = torch.eye(2, device=points.device, dtype=points.dtype)
        return identity.expand(len(points), 2, 2)

    def compose(self, state: Tensor, delta: Tensor) -> Tensor:
        return state + delta

    def inverse(self, state: Tensor) -> Tensor:
        return -state
