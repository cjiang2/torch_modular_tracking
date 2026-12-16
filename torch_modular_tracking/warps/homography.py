import torch
from torch import Tensor

from ..errors import TrackingError
from ..ops.projective import project_points
from .base import Warp, rows


class Homography(Warp):
    r"""Projective warp with state $p = (p_0, \ldots, p_7)$ in row-major order.

    $$
    H(p) = \begin{bmatrix}
        1 + p_0 & p_1     & p_2 \\
        p_3     & 1 + p_4 & p_5 \\
        p_6     & p_7     & 1
    \end{bmatrix}
    $$

    For each pixel $(x, y)$, divide both transformed coordinates by
    $z = p_6 x + p_7 y + 1$.
    """

    dof = 8

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix.view(-1)[:8] += state
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        # Composition and inversion can change the arbitrary projective scale.
        if not torch.isfinite(matrix[2, 2]) or matrix[2, 2].abs() <= 1e-8:
            raise TrackingError("cannot normalize the homography")
        identity = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
        return (matrix / matrix[2, 2] - identity).flatten()[:8]

    def compose_exp(self, state: Tensor, delta: Tensor) -> Tensor:
        """Right-compose the exponential of a trace-free generator."""
        # The eight Jacobian columns are the entries of A except A[2,2].
        # Removing trace(A)/3 times I changes only projective scale, so at
        # identity this has exactly the same pixel derivatives as I + A.
        tangent = torch.cat((delta, delta.new_zeros(1))).reshape(3, 3)
        identity = torch.eye(3, device=delta.device, dtype=delta.dtype)
        generator = tangent - (tangent.trace() / 3) * identity
        return self.from_matrix(self.to_matrix(state) @ torch.linalg.matrix_exp(generator))

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        matrix = self.to_matrix(state)
        self._validate(matrix)
        return project_points(points, matrix)[0]

    def spatial_jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        matrix = self.to_matrix(state)
        xy, z = project_points(points, matrix)
        return (matrix[:2, :2] - xy[:, :, None] * matrix[2, :2]) / z[:, None, None]

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        xy, z = project_points(points, self.to_matrix(state))
        x, y = points.T
        u, v = xy.T
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        # The last two parameters change the denominator of both coordinates.
        return rows(
            (x, y, one, zero, zero, zero, -u * x, -u * y),
            (zero, zero, zero, x, y, one, -v * x, -v * y),
        ) / z[:, None, None]
