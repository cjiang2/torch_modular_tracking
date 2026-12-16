import torch
from torch import Tensor, nn

from ..errors import TrackingError


class BaseSSM(nn.Module):
    """Direct motion parameters. The zero state maps reference pixels to themselves."""

    size: int

    def identity(self, points: Tensor) -> Tensor:
        return points.new_zeros(self.size)

    def state_to_matrix(self, state: Tensor) -> Tensor:
        r"""Return the $3 \times 3$ homogeneous matrix $H(p)$ for state $p$.

        Each reference pixel $(x, y)$ maps to a pixel in the current frame:

        $$
        \begin{bmatrix} u \\ v \\ z \end{bmatrix}
        = H(p) \begin{bmatrix} x \\ y \\ 1 \end{bmatrix},
        \qquad (x', y') = (u/z, v/z).
        $$
        """
        raise NotImplementedError

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        """Extract this warp's state vector from its 3×3 homogeneous matrix."""
        raise NotImplementedError

    def additive_update(self, state: Tensor, delta: Tensor) -> Tensor:
        """Add the increment directly to the current warp parameters."""
        return state + delta

    def compositional_update(self, state: Tensor, delta: Tensor) -> Tensor:
        """Apply the local warp to reference points first, then the current warp."""
        current_matrix = self.state_to_matrix(state)
        delta_matrix = self.state_to_matrix(delta)
        # With column vectors, the rightmost matrix acts first.
        return self.matrix_to_state(current_matrix @ delta_matrix)

    def inverse(self, state: Tensor) -> Tensor:
        """Return the state that undoes the current warp."""
        matrix = self.state_to_matrix(state)
        self._validate(matrix)
        try:
            return self.matrix_to_state(torch.linalg.inv(matrix))
        except torch.linalg.LinAlgError as exc:
            raise TrackingError("cannot invert a singular warp") from exc

    @staticmethod
    def _validate(matrix: Tensor):
        det = torch.linalg.det(matrix)
        if not torch.isfinite(det) or det.abs() <= 1e-8:
            raise TrackingError("singular or nonfinite warp")

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        """Warp N rows of (x, y) pixels. Affine models have a constant last row."""
        matrix = self.state_to_matrix(state)
        self._validate(matrix)
        return points @ matrix[:2, :2].T + matrix[:2, 2]

    def spatial_jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        """dW/d(x, y): one 2×2 matrix, or one per point for a homography."""
        return self.state_to_matrix(state)[:2, :2]

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        """Project N image gradients through dW/dstate, returning N×D."""
        raise NotImplementedError
