"""Reference support and bilinear sampling in pixel-center (x, y) coordinates."""

import torch
from torch import Tensor
from torch.nn import functional as F


def in_frame(points: Tensor, frame: Tensor) -> bool:
    height, width = frame.shape[-2:]
    limit = points.new_tensor([width - 1, height - 1])
    return bool(((points >= 0) & (points <= limit)).all())


def _edge_sides(vertices: Tensor, points: Tensor) -> Tensor:
    """Signed cross products of every directed edge with every point."""
    edges = vertices.roll(-1, 0) - vertices
    offsets = points[:, None] - vertices
    cross = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
    # A fractional grid point on a sloped edge may round to either side.
    # Convert coordinate roundoff to cross-product units for each edge.
    tolerance = 2 * torch.finfo(vertices.dtype).eps * vertices.abs().amax() * edges.abs().sum(1)
    return torch.where(cross.abs() <= tolerance, 0.0, cross)


def is_convex(vertices: Tensor) -> bool:
    """Check a V×2 outline in either winding, rejecting crossed or repeated edges."""
    if len(vertices) < 3 or len(vertices.unique(dim=0)) != len(vertices):
        return False
    # All vertices must lie on the same side of every directed edge.
    # Both signs mean a crossing or indentation; neither means zero area.
    sides = _edge_sides(vertices, vertices)
    return bool((sides < 0).any() != (sides > 0).any())


def inside_polygon(vertices: Tensor, points: Tensor) -> Tensor:
    """Include the boundary for either winding of an ordered convex polygon."""
    sides = _edge_sides(vertices, points)
    return (sides >= 0).all(1) | (sides <= 0).all(1)


@torch.no_grad()
def region_vertices(frame: Tensor, region, *, dtype: torch.dtype | None = None) -> Tensor:
    """Validate the outline, expanding opposite corners into a rectangle."""
    vertices = torch.as_tensor(region, dtype=dtype or frame.dtype, device=frame.device).clone()
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 2:
        raise ValueError("region must contain at least two (x, y) points")
    if not in_frame(vertices, frame):
        raise ValueError("region must lie within the image")

    if len(vertices) == 2:
        lo, hi = vertices.amin(0), vertices.amax(0)
        top_right = torch.stack((hi[0], lo[1]))
        bottom_left = torch.stack((lo[0], hi[1]))
        vertices = torch.stack((lo, top_right, hi, bottom_left))

    if not is_convex(vertices):
        raise ValueError("expected distinct vertices of a nondegenerate convex polygon in order")
    return vertices


def masked_grid(vertices: Tensor, resolution: tuple[int, int]) -> Tensor:
    """Span the bounding box and keep points inside or on the polygon."""
    lo, hi = vertices.amin(0), vertices.amax(0)
    cols, rows = resolution
    xs = torch.linspace(lo[0], hi[0], cols, device=lo.device, dtype=lo.dtype)
    ys = torch.linspace(lo[1], hi[1], rows, device=lo.device, dtype=lo.dtype)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    points = torch.stack((x, y), dim=-1).reshape(-1, 2)
    return points[inside_polygon(vertices, points)]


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
