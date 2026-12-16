import torch
from torch import Tensor

from .base import Warp, rows


class ASRT(Warp):
    r"""MTF's anisotropic scaling, rotation and translation, $p=(t_x,t_y,a,b,c)$.

    $$
    H(p) = \begin{bmatrix}
        1+a & -b & t_x \\
        b & 1+c & t_y \\
        0 & 0 & 1
    \end{bmatrix}
    $$

    The off-diagonal terms are tied. Products can leave this family, so
    extract the lower-left coefficient as in MTF's ASRT::getStateFromWarp.
    """

    dof = 5

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = super().to_matrix(state)
        a, b, c = state[2:]
        matrix[:2, :2] += torch.stack((a, -b, b, c)).reshape(2, 2)
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1,
                            matrix[1, 0], matrix[1, 1] - 1))

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        x, y = points.T
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        return rows((one, zero, x, -y, zero), (zero, one, zero, x, y))

    def right_jacobian(
        self, points: Tensor, state: Tensor, J_identity: Tensor | None = None
    ) -> Tensor:
        if J_identity is None:
            J_identity = self.jacobian(points, state)
        # After projection, the translation and (a, b) both transform by A.
        # The remaining coefficient changes by -b δb + (1+c) δc.
        A = self.spatial_jacobian(points, state)
        J_compose = state.new_zeros(5, 5)
        J_compose[:2, :2] = A
        J_compose[2:4, 2:4] = A
        J_compose[4, 3:] = A[:, 1]
        return J_identity @ J_compose
