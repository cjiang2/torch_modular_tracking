"""Bilinear sampling in pixel-center (x, y) coordinates."""

import torch
from torch import Tensor
from torch.nn import functional as F


def in_frame(points: Tensor, frame: Tensor) -> bool:
    height, width = frame.shape[-2:]
    limit = points.new_tensor([width - 1, height - 1])
    return bool(((points >= 0) & (points <= limit)).all())


def sample(frame: Tensor, points: Tensor) -> Tensor:
    """Sample (..., N, 2) points as (..., N*C), interleaving channels at each site."""
    height, width = frame.shape[-2:]
    grid = (2 * points + 1) / points.new_tensor([width, height]) - 1
    values = F.grid_sample(
        frame[None],
        grid.reshape(1, 1, -1, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    values = values[0, :, 0].T
    if points.ndim == 1:
        return values[0].squeeze(-1)
    return values.reshape(*points.shape[:-2], -1)


def sample_with_gradient(frame: Tensor, points: Tensor) -> tuple[Tensor, Tensor]:
    """Return (N*C,) intensities and (N, C, 2) central differences at ±1 pixel."""
    offsets = points.new_tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    stencil = sample(frame, points + offsets[:, None])
    center, right, left, down, up = stencil.unflatten(-1, (-1, frame.shape[0]))
    gradient = 0.5 * torch.stack((right - left, down - up), dim=-1)
    # Interpolation roundoff on a flat axis would look like a real direction
    # of motion once the least-squares columns are scaled to unit length.
    noise = 2 * torch.finfo(center.dtype).eps * center.abs().amax(0)[:, None]
    gradient = torch.where(gradient.abs().amax(0) <= noise, 0.0, gradient)
    return center.flatten(), gradient
