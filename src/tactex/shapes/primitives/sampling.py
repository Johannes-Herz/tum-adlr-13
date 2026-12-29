from collections.abc import Callable

import numpy as np

from tactex.shapes.primitives.config import (
    ArcConfig,
    BlobConfig,
    CapsuleConfig,
    CircleConfig,
    EllipseConfig,
    GridConfig,
    PolygonConfig,
    PrimitiveConfig,
    RectangleConfig,
    TriangleConfig,
)

type SampleParams = dict[str, np.ndarray]
"""Dictionary mapping parameter names (e.g. `"centers"`, `"radii"`) to batched arrays of shape `(B, ...)`."""
type SampleFunction = Callable[
    [PrimitiveConfig, GridConfig, np.random.Generator], SampleParams
]
"""Callable that samples a batch of primitive parameters given primitive and grid configurations."""

type ExtentFunction = Callable[[SampleParams], tuple[np.ndarray, np.ndarray]]
"""Callable returning the half extents `(ex, ey)`, each of shape `(B,)`, of origin-centered shapes."""


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _shrink_to_fit(
    extent_x: np.ndarray, extent_y: np.ndarray, grid_config: GridConfig
) -> np.ndarray:
    """Per-shape scale factor (<= 1) so that half extents fit into half the grid span."""
    half_span: float = grid_config.span / 2
    largest: np.ndarray = np.maximum(np.maximum(extent_x, extent_y), 1e-12)
    return np.minimum(1.0, half_span / largest)


def _resample(
    sample: Callable[[int], SampleParams],
    is_bad: Callable[[SampleParams], np.ndarray],
    num_samples: int,
    max_retries: int,
) -> SampleParams:
    """Rejection sampling: redraw shapes flagged by `is_bad` up to `max_retries` times.

    Args:
        sample: Draws parameters for `k` shapes.
        is_bad: Returns a boolean mask of shape `(B,)` marking shapes to redraw.
        num_samples: Number of shapes to sample.
        max_retries: Maximum number of resampling rounds.

    Returns:
        Sampled parameters, each of shape `(num_samples, ...)`. Shapes may
        still be bad if `max_retries` was exhausted.
    """
    params: SampleParams = sample(num_samples)
    for _ in range(max_retries):
        bad: np.ndarray = is_bad(params)
        if not bad.any():
            break
        resampled: SampleParams = sample(int(bad.sum()))
        for key, value in params.items():
            value[bad] = resampled[key]
    return params


def _sample_to_fit(
    sample: Callable[[int], SampleParams],
    extents: ExtentFunction,
    scale_keys: tuple[str, ...],
    num_samples: int,
    max_retries: int,
    grid_config: GridConfig,
    is_invalid: Callable[[SampleParams], np.ndarray] | None = None,
) -> SampleParams:
    """Sample origin-centered shapes whose half extents fit into the grid.

    Shapes that do not fit (or are flagged by `is_invalid`) are resampled up
    to `max_retries` times (rejection sampling, which keeps the configured
    distribution). Shapes that still do not fit afterwards are uniformly
    shrunk until they do, by scaling all parameters listed in `scale_keys`.
    This guarantees that every returned shape fits, without silently
    producing out-of-grid shapes.

    Args:
        sample: Draws parameters for `k` origin-centered shapes.
        extents: Computes the half extents of the shapes from their parameters.
        scale_keys: Length-like parameters that are scaled when shrinking.
        num_samples: Number of shapes to sample.
        max_retries: Number of resampling rounds before falling back to shrinking.
        grid_config: Grid the shapes must fit into.
        is_invalid: Optional extra, shape-specific rejection criterion
            (e.g. a triangle area range). It is only enforced by resampling,
            not by the shrinking fallback.

    Returns:
        Sampled parameters, each of shape `(num_samples, ...)`.
    """
    half_span: float = grid_config.span / 2

    def _is_bad(params: SampleParams) -> np.ndarray:
        extent_x, extent_y = extents(params)
        bad: np.ndarray = (extent_x > half_span) | (extent_y > half_span)
        if is_invalid is not None:
            bad |= is_invalid(params)
        return bad

    params: SampleParams = _resample(
        sample=sample,
        is_bad=_is_bad,
        num_samples=num_samples,
        max_retries=max_retries,
    )

    scale: np.ndarray = _shrink_to_fit(*extents(params), grid_config=grid_config)
    for key in scale_keys:
        value: np.ndarray = params[key]
        params[key] = value * scale.reshape(-1, *([1] * (value.ndim - 1)))
    return params


def _place_symmetric(
    extent_x: np.ndarray,
    extent_y: np.ndarray,
    grid_config: GridConfig,
    rng: np.random.Generator,
    center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Sample centers so that point-symmetric shapes with the given half extents lie inside the grid.

    With a fixed `center`, every shape is placed there and no random numbers are drawn.
    """
    if center is not None:
        return np.tile(np.asarray(center, dtype=float), (extent_x.shape[0], 1))
    cx: np.ndarray = rng.uniform(
        grid_config.min_coord + extent_x, grid_config.max_coord - extent_x
    )
    cy: np.ndarray = rng.uniform(
        grid_config.min_coord + extent_y, grid_config.max_coord - extent_y
    )
    return np.stack([cx, cy], axis=-1)


def _vertex_extents(params: SampleParams) -> tuple[np.ndarray, np.ndarray]:
    """Rotation-invariant half extents of origin-centered vertices: their maximum radius."""
    radii: np.ndarray = np.linalg.norm(params["vertices"], axis=-1).max(axis=1)
    return radii, radii


def _place_vertices(
    local_vertices: np.ndarray,
    grid_config: GridConfig,
    rng: np.random.Generator,
    center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Randomly rotate origin-centered vertices (n, V, 2) and translate them into the grid.

    The vertices must already fit within a radius of half the grid span (see
    `_vertex_extents`), which guarantees that the bounding box fits for any
    rotation. Placement uses the actual (asymmetric) bounding box. With a fixed
    `center`, the bounding box is centered there instead of placed randomly.
    """
    angles: np.ndarray = rng.uniform(0.0, 2 * np.pi, size=(local_vertices.shape[0],))
    _cos, _sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    x, y = local_vertices[..., 0], local_vertices[..., 1]
    rotated: np.ndarray = np.stack([_cos * x - _sin * y, _sin * x + _cos * y], axis=-1)

    if center is not None:
        bbox_center: np.ndarray = (rotated.min(axis=1) + rotated.max(axis=1)) / 2
        offset: np.ndarray = np.asarray(center, dtype=float) - bbox_center
        return rotated + offset[:, None, :]

    low: np.ndarray = grid_config.min_coord - rotated.min(axis=1)
    high: np.ndarray = grid_config.max_coord - rotated.max(axis=1)
    centers: np.ndarray = rng.uniform(low, high)
    return rotated + centers[:, None, :]


def _rotated_box_extents(
    half_x: np.ndarray, half_y: np.ndarray, angles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Half extents of the axis-aligned bounding box of a rotated box."""
    c, s = np.abs(np.cos(angles)), np.abs(np.sin(angles))
    return c * half_x + s * half_y, s * half_x + c * half_y


# --------------------------------------------------------------------------- #
# Samplers
# --------------------------------------------------------------------------- #


def circle(
    primitive_config: CircleConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    min_radius: float = max(primitive_config.min_radius, 0.0)
    max_radius: float = primitive_config.max_radius

    def _sample(k: int) -> SampleParams:
        return {"radii": rng.uniform(low=min_radius, high=max_radius, size=(k,))}

    def _extents(params: SampleParams) -> tuple[np.ndarray, np.ndarray]:
        return params["radii"], params["radii"]

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_extents,
        scale_keys=("radii",),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    params["centers"] = _place_symmetric(
        *_extents(params), grid_config, rng, center=primitive_config.center
    )
    return params


def rectangle(
    primitive_config: RectangleConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    min_size: float = max(primitive_config.min_size, 0.0)
    max_size: float = primitive_config.max_size
    min_angle: float = max(primitive_config.min_angle, 0.0)
    max_angle: float = min(primitive_config.max_angle, np.pi / 2)

    def _sample(k: int) -> SampleParams:
        return {
            "sizes": rng.uniform(low=min_size, high=max_size, size=(k, 2)),
            "angles": rng.uniform(low=min_angle, high=max_angle, size=(k,)),
        }

    def _extents(params: SampleParams) -> tuple[np.ndarray, np.ndarray]:
        half_sizes: np.ndarray = params["sizes"] / 2
        return _rotated_box_extents(
            half_sizes[:, 0], half_sizes[:, 1], params["angles"]
        )

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_extents,
        scale_keys=("sizes",),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    params["centers"] = _place_symmetric(
        *_extents(params), grid_config, rng, center=primitive_config.center
    )
    return params


def triangle(
    primitive_config: TriangleConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    min_area: float = max(primitive_config.min_area, 0.0)
    max_area: float = primitive_config.max_area
    min_height: float = max(primitive_config.min_height, 0.0)
    max_height: float = primitive_config.max_height

    def _sample(k: int) -> SampleParams:
        # Draw corners in the grid square, then center them at their centroid;
        # rotation and position are randomized later by `_place_vertices`.
        vertices: np.ndarray = rng.uniform(
            low=grid_config.min_coord, high=grid_config.max_coord, size=(k, 3, 2)
        )
        return {"vertices": vertices - vertices.mean(axis=1, keepdims=True)}

    def _is_invalid(params: SampleParams) -> np.ndarray:
        vertices: np.ndarray = params["vertices"]
        ab, ac = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
        areas: np.ndarray = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) / 2.0
        edges: np.ndarray = np.roll(vertices, -1, axis=1) - vertices
        edge_lengths: np.ndarray = np.maximum(np.linalg.norm(edges, axis=-1), 1e-12)
        min_heights: np.ndarray = (2 * areas[:, None] / edge_lengths).min(axis=1)
        return (
            (areas < min_area)
            | (areas > max_area)
            | (min_heights < min_height)
            | (min_heights > max_height)
        )

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_vertex_extents,
        scale_keys=("vertices",),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
        is_invalid=_is_invalid,
    )
    return {
        "vertices": _place_vertices(
            params["vertices"], grid_config, rng, center=primitive_config.center
        )
    }


def polygon(
    primitive_config: PolygonConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    min_v: int = max(primitive_config.min_vertices, 3)
    max_v: int = max(primitive_config.max_vertices, min_v)
    index: np.ndarray = np.arange(max_v)[None, :]

    def _sample(k: int) -> SampleParams:
        num_vertices: np.ndarray = rng.integers(min_v, max_v + 1, size=(k,))
        radii: np.ndarray = rng.uniform(
            primitive_config.min_radius, primitive_config.max_radius, size=(k,)
        )
        concavity: np.ndarray = np.clip(
            rng.uniform(
                primitive_config.min_concavity,
                primitive_config.max_concavity,
                size=(k,),
            ),
            0.0,
            0.95,
        )

        # Evenly spaced angles per shape (only the first `num_vertices` are used),
        # jittered by up to +-angle_jitter/2 of the spacing so the order is kept.
        spacing: np.ndarray = (2 * np.pi / num_vertices)[:, None]
        jitter: np.ndarray = rng.uniform(-0.5, 0.5, size=(k, max_v))
        vertex_angles: np.ndarray = (
            index + primitive_config.angle_jitter * jitter
        ) * spacing
        radial_factors: np.ndarray = rng.uniform(
            1.0 - concavity[:, None], 1.0, size=(k, max_v)
        )
        vertex_radii: np.ndarray = radii[:, None] * radial_factors

        local: np.ndarray = np.stack(
            [
                vertex_radii * np.cos(vertex_angles),
                vertex_radii * np.sin(vertex_angles),
            ],
            axis=-1,
        )
        # Pad shapes with fewer vertices by repeating their last real vertex.
        gather: np.ndarray = np.minimum(index, (num_vertices - 1)[:, None])
        return {"vertices": np.take_along_axis(local, gather[:, :, None], axis=1)}

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_vertex_extents,
        scale_keys=("vertices",),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    return {
        "vertices": _place_vertices(
            params["vertices"], grid_config, rng, center=primitive_config.center
        )
    }


def capsule(
    primitive_config: CapsuleConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    def _sample(k: int) -> SampleParams:
        lengths: np.ndarray = rng.uniform(
            max(primitive_config.min_length, 0.0),
            primitive_config.max_length,
            size=(k,),
        )
        return {
            "half_lengths": lengths / 2,
            "radii": rng.uniform(
                max(primitive_config.min_radius, 1e-6),
                primitive_config.max_radius,
                size=(k,),
            ),
            "angles": rng.uniform(
                primitive_config.min_angle, primitive_config.max_angle, size=(k,)
            ),
        }

    def _extents(params: SampleParams) -> tuple[np.ndarray, np.ndarray]:
        extent_x, extent_y = _rotated_box_extents(
            params["half_lengths"], np.zeros_like(params["radii"]), params["angles"]
        )
        return extent_x + params["radii"], extent_y + params["radii"]

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_extents,
        scale_keys=("half_lengths", "radii"),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    params["centers"] = _place_symmetric(
        *_extents(params), grid_config, rng, center=primitive_config.center
    )
    return params


def blob(
    primitive_config: BlobConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    harmonics: np.ndarray = np.arange(2, max(primitive_config.max_harmonic, 2) + 1)
    t: np.ndarray = np.linspace(
        0.0, 2 * np.pi, primitive_config.num_points, endpoint=False
    )

    def _sample(k: int) -> SampleParams:
        base_radii: np.ndarray = rng.uniform(
            primitive_config.min_radius, primitive_config.max_radius, size=(k,)
        )
        irregularity: np.ndarray = rng.uniform(
            primitive_config.min_irregularity,
            primitive_config.max_irregularity,
            size=(k,),
        )
        amplitudes: np.ndarray = rng.normal(size=(k, harmonics.size)) / (
            harmonics[None, :] ** primitive_config.decay
        )
        amplitudes *= (
            irregularity / np.maximum(np.abs(amplitudes).sum(axis=1), 1e-12)
        )[:, None]
        phases: np.ndarray = rng.uniform(0.0, 2 * np.pi, size=(k, harmonics.size))

        waves: np.ndarray = np.cos(
            harmonics[None, :, None] * t[None, None, :] + phases[:, :, None]
        )  # (k, K, T)
        radii: np.ndarray = base_radii[:, None] * (
            1.0 + np.einsum("nk,nkt->nt", amplitudes, waves)
        )
        local: np.ndarray = np.stack(
            [radii * np.cos(t)[None, :], radii * np.sin(t)[None, :]], axis=-1
        )
        return {"vertices": local}

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_vertex_extents,
        scale_keys=("vertices",),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    return {
        "vertices": _place_vertices(
            params["vertices"], grid_config, rng, center=primitive_config.center
        )
    }


def ellipse(
    primitive_config: EllipseConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    def _sample(k: int) -> SampleParams:
        return {
            "semi_axes": rng.uniform(
                max(primitive_config.min_semi_axis, 1e-6),
                primitive_config.max_semi_axis,
                size=(k, 2),
            ),
            "angles": rng.uniform(
                primitive_config.min_angle, primitive_config.max_angle, size=(k,)
            ),
        }

    def _extents(params: SampleParams) -> tuple[np.ndarray, np.ndarray]:
        a, b = params["semi_axes"][:, 0], params["semi_axes"][:, 1]
        c, s = np.cos(params["angles"]), np.sin(params["angles"])
        return np.hypot(a * c, b * s), np.hypot(a * s, b * c)

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_extents,
        scale_keys=("semi_axes",),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    params["centers"] = _place_symmetric(
        *_extents(params), grid_config, rng, center=primitive_config.center
    )
    return params


def _arc_bbox_centers(
    radii: np.ndarray, apertures: np.ndarray, angles: np.ndarray
) -> np.ndarray:
    """Bounding-box centers `(k, 2)` of arcs whose circle center is the origin.

    The round-capped band extends the centerline by the same amount on every side, so the
    centerline's bounding box has the same center.
    """
    middle: np.ndarray = angles + np.pi / 2  # arcs are symmetric around local +y
    half: np.ndarray = apertures / 2

    def _reach(direction: float) -> np.ndarray:
        """Largest centerline coordinate along `direction`."""
        gap: np.ndarray = np.abs((direction - middle + np.pi) % (2 * np.pi) - np.pi)
        return radii * np.cos(np.maximum(gap - half, 0.0))

    return np.stack(
        [
            (_reach(0.0) - _reach(np.pi)) / 2,
            (_reach(np.pi / 2) - _reach(3 * np.pi / 2)) / 2,
        ],
        axis=-1,
    )


def arc(
    primitive_config: ArcConfig, grid_config: GridConfig, rng: np.random.Generator
) -> SampleParams:
    def _sample(k: int) -> SampleParams:
        radii: np.ndarray = rng.uniform(
            max(primitive_config.min_radius, 1e-6),
            primitive_config.max_radius,
            size=(k,),
        )
        thicknesses: np.ndarray = rng.uniform(
            max(primitive_config.min_thickness, 1e-6),
            primitive_config.max_thickness,
            size=(k,),
        )
        apertures: np.ndarray = rng.uniform(
            max(primitive_config.min_aperture, 1e-3),
            min(primitive_config.max_aperture, 2 * np.pi),
            size=(k,),
        )
        is_ring: np.ndarray = rng.uniform(size=(k,)) < primitive_config.ring_probability
        return {
            "radii": radii,
            # Keep a visible hole: the band may cover at most 80% of the radius.
            "thicknesses": np.minimum(thicknesses, 1.6 * radii),
            "apertures": np.where(is_ring, 2 * np.pi, apertures),
            "angles": rng.uniform(0.0, 2 * np.pi, size=(k,)),
        }

    def _extents(params: SampleParams) -> tuple[np.ndarray, np.ndarray]:
        # Conservative bound: the full circle of radius r + thickness / 2.
        outer: np.ndarray = params["radii"] + params["thicknesses"] / 2
        return outer, outer

    params: SampleParams = _sample_to_fit(
        sample=_sample,
        extents=_extents,
        scale_keys=("radii", "thicknesses"),
        num_samples=primitive_config.num_samples,
        max_retries=primitive_config.max_retries,
        grid_config=grid_config,
    )
    params["centers"] = _place_symmetric(
        *_extents(params), grid_config, rng, center=primitive_config.center
    )
    if primitive_config.center is not None:
        # Open arcs fill only part of their circle: center the visible shape instead.
        params["centers"] -= _arc_bbox_centers(
            params["radii"], params["apertures"], params["angles"]
        )
    return params


REGISTRY: dict[str, SampleFunction] = {
    "circle": circle,
    "rectangle": rectangle,
    "triangle": triangle,
    "polygon": polygon,
    "capsule": capsule,
    "blob": blob,
    "ellipse": ellipse,
    "arc": arc,
}
