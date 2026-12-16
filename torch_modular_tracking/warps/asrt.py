import torch
from torch import Tensor

from .base import BaseSSM


class ASRT(BaseSSM):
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

    size = 5

    def state_to_matrix(self, state: Tensor) -> Tensor:
        tx, ty, a, b, c = state
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[0] = torch.stack((1 + a, -b, tx))
        matrix[1] = torch.stack((b, 1 + c, ty))
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1,
                            matrix[1, 0], matrix[1, 1] - 1))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        x, y = points.T
        gx, gy = gradient.T
        return torch.stack((gx, gy, gx * x, gy * x - gx * y, gy * y), 1)

    def compositional_pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        # Differentiate the projected product, not the unrestricted affine
        # product: b' = b + b * delta_a + (1 + c) * delta_b.
        sx, b, sy = 1 + state[2], state[3], 1 + state[4]
        gx, gy, ja, jb, jc = self.pixel_jacobian(points, state, gradient).T
        return torch.stack((sx * gx + b * gy, sy * gy - b * gx, sx * ja + b * jb,
                            sy * jb - b * (ja + jc), sy * jc), 1)
