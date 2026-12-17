from math import isfinite

import torch
from torch import Tensor, nn

from .appearance import (
    CCRE, KLD, MI, NCC, RSCV, SAD, SCV, SPSS, SSD, SSIM, ZNCC,
    Charbonnier, GemanMcClure, PerChannelNCC,
)
from .errors import TrackingError
from .ops.polygons import masked_grid, prepare_region
from .ops.sampling import in_frame
from .solvers import ESM, FALK, FCLK, IALK, ICLK, LMES
from .warps import ASRT, AST, IST, Affine, Homography, Isometry, Similitude, Translation


_APPEARANCE = {
    "ssd": SSD,
    "ncc": NCC,
    "per_channel_ncc": PerChannelNCC,
    "zncc": ZNCC,
    "spss": SPSS,
    "ssim": SSIM,
    "scv": SCV,
    "rscv": RSCV,
    "sad": SAD,
    "charbonnier": Charbonnier,
    "geman_mcclure": GemanMcClure,
    "kld": KLD,
    "mi": MI,
    "ccre": CCRE,
}
_WARPS = {
    "translation": Translation,
    "isometry": Isometry,
    "ist": IST,
    "similitude": Similitude,
    "ast": AST,
    "asrt": ASRT,
    "affine": Affine,
    "homography": Homography,
}
_SOLVERS = {"falk": FALK, "ialk": IALK, "fclk": FCLK, "iclk": ICLK, "esm": ESM, "lmes": LMES}


def _build(kind, spec, choices, *dependencies):
    if isinstance(spec, str):
        spec = {"name": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
        raise ValueError(f"{kind} must be a name or a dictionary with a string 'name'")
    options = spec.copy()
    name = options.pop("name")
    if name not in choices:
        raise ValueError(f"unknown {kind} {name!r}; available: {', '.join(choices)}")
    return choices[name](*dependencies, **options)


class Tracker(nn.Module):
    """Track a fixed grayscale or RGB template. Coordinates are rows of (x, y) pixels.

    Pass one (1, H, W) grayscale or (3, H, W) RGB tensor per frame.
    Use the same frame shape and preprocessing throughout the sequence.
    Coordinates refer to the processed image. Intensities are cast without rescaling.
    Select the tracker dtype before initialization. Device-only moves are safe afterward.

    Pass component names or dictionaries such as {"name": "falk", "max_iters": 10}.
    Resolution is (columns, rows) before masking the grid to the polygon.
    """

    def __init__(self, appearance="ssd", solver="falk", warp="translation", *, resolution=(50, 50)):
        super().__init__()
        if (
            not isinstance(resolution, (tuple, list))
            or len(resolution) != 2
            or any(type(n) is not int or n < 2 for n in resolution)
        ):
            raise ValueError("resolution must be (columns, rows), both integers >= 2")
        self.resolution = tuple(resolution)
        appearance = _build("appearance", appearance, _APPEARANCE)
        warp = _build("warp", warp, _WARPS)
        self.solver = _build("solver", solver, _SOLVERS, appearance, warp)

        self.register_buffer("state", torch.empty(0), persistent=False)
        self._reference = nn.Module()
        self._frame_shape = None

    @property
    def appearance(self):
        return self.solver.appearance

    @property
    def warp(self):
        return self.solver.warp

    @property
    def reference(self) -> dict[str, Tensor]:
        """Fixed target tensors, including the derivatives used by this solver."""
        # Get the current buffers: .to() can replace the tensors.
        return dict(self._reference.named_buffers())

    @property
    def vertices(self) -> Tensor | None:
        return self.reference.get("vertices")

    @property
    def template(self) -> Tensor | None:
        """Reference intensities, one row per point and one column per channel."""
        return self.reference.get("template")

    @property
    def points(self) -> Tensor | None:
        """Reference pixels in the same precision as the public warp state."""
        points = self.reference.get("points")
        return None if points is None else points.to(dtype=self.state.dtype)

    @property
    def region(self) -> Tensor:
        vertices = self.vertices
        if vertices is None:
            raise RuntimeError("call initialize(frame, region) first")
        return self.warp(vertices, self.state)

    def _frame(self, frame: Tensor) -> Tensor:
        """Convert directly to the precision used for sampling and solving."""
        if not isinstance(frame, Tensor) or frame.ndim != 3 or frame.shape[0] not in (1, 3) or not frame.numel():
            raise ValueError("expected a nonempty (1, H, W) or (3, H, W) frame")
        compute_dtype = torch.float64 if isinstance(self.warp, Homography) else self.state.dtype
        # Bytes always convert to finite values. Otherwise check after casting:
        # the maximum magnitude propagates NaN and either sign of infinity.
        check_finite = frame.dtype != torch.uint8
        frame = frame.to(device=self.state.device, dtype=compute_dtype)
        if check_finite and not isfinite(frame.abs().amax().item()):
            raise ValueError("frame contains nonfinite intensities")
        return frame

    def initialize(self, frame: Tensor, region, padding: float = 0) -> Tensor:
        """Fit one motion to the convex hull of (x, y) points in any order.

        Padding expands the hull by a square of radius `padding` pixels. Use
        positive padding for a single point or collinear points. Two unpadded
        points expand to four rectangle corners; all other outputs follow input order.

        Sampling respects the caller's gradient mode. Use torch.inference_mode()
        around initialization and the update loop for inference-only sequences.
        """
        frame = self._frame(frame)
        # Build the same pixel grid for every warp, then promote it once for fitting.
        region = torch.as_tensor(region, dtype=self.state.dtype, device=frame.device)
        vertices, polygon = prepare_region(region, padding)
        if not in_frame(vertices, frame):
            raise ValueError("region must lie within the image")
        points = masked_grid(polygon, self.resolution, image_shape=frame.shape[-2:]).to(frame.dtype)
        if len(points) < self.warp.dof:
            raise ValueError("too few samples for this motion model; increase resolution")

        reference = self.solver.prepare_reference(frame, points)
        reference["vertices"] = vertices
        # Build the complete target before replacing the previous one.
        buffers = nn.Module()
        for name, tensor in reference.items():
            buffers.register_buffer(name, tensor, persistent=False)
        state = self.warp.identity(vertices)
        initial = self.warp(vertices, state)
        self._reference = buffers
        self._frame_shape = frame.shape
        self.state = state
        return initial

    def forward(self, frame: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Return the refined pose and vertices without changing the stored pose."""
        reference = self.reference
        if not reference:
            raise RuntimeError("call initialize(frame, region) first")
        if state.shape != self.state.shape:
            raise ValueError(f"expected state of shape {tuple(self.state.shape)}")
        frame = self._frame(frame)
        if frame.shape != self._frame_shape:
            raise ValueError(f"expected frame shape {tuple(self._frame_shape)}, got {tuple(frame.shape)}")
        if reference["template"].dtype != frame.dtype:
            raise RuntimeError("template precision changed; call initialize(frame, region) again")
        seed = state.to(device=frame.device, dtype=frame.dtype)
        pose = self.solver(frame, reference, seed)
        refined = pose.to(dtype=self.state.dtype)
        vertices = self.warp(reference["vertices"], refined)
        if not in_frame(vertices, frame):
            raise TrackingError("tracked region left the image")
        return refined, vertices

    @torch.inference_mode()
    def update(self, frame: Tensor) -> Tensor:
        """Track from the last accepted pose. A failed frame leaves it intact."""
        self.state, vertices = self(frame, self.state)
        return vertices
