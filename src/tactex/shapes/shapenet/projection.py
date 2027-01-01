"""Canonical-view projection of ShapeNet meshes onto 2D occupancy grids.

ShapeNetCore v2 ``model_normalized.obj`` files are aligned per category (+Y up, consistent
front). Instead of a uniform random 3D rotation, which often yields degenerate silhouettes
(a guitar seen edge-on, a chair seen from above), every category is viewed along a fixed
object axis. Variety comes from a free in-plane (2D) rotation, an optional small 3D tilt and an
optional mirror.

Viewing along +a or -a gives the same silhouette up to a mirror, so only three view axes exist.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
import trimesh
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

ViewAxis = Literal["x", "y", "z"]
VIEW_AXES: tuple[ViewAxis, ...] = ("x", "y", "z")
Placement = Literal["center", "random"]

# Object axis the camera looks along, per ShapeNet category id. Chosen from silhouette-area
# measurements and checked visually on sample sheets. The pure max-area rule picks the top view
# (y) for bench, chair, lamp and piano, which is the least recognizable view there.
CANONICAL_VIEW_AXIS: dict[str, ViewAxis] = {
    "02691156": "y",  # airplane: top view
    "02773838": "z",  # bag: front
    "02828884": "z",  # bench: front
    "03001627": "x",  # chair: side profile
    "03325088": "x",  # faucet: side, spout visible
    "03467517": "z",  # guitar: front
    "03593526": "z",  # jar: front, handles visible
    "03624134": "x",  # knife: flat side of the blade
    "03636649": "x",  # lamp: side
    "03797390": "x",  # mug: side, handle visible
    "03928116": "z",  # piano: front (weak from any axis)
    "03948459": "x",  # pistol: side
    "04099429": "y",  # rocket: top view, fins and wings visible (z looks along the body)
    "04225987": "z",  # skateboard: front, wheels and axle visible (side view is 1-3 px thin)
}

# Rotations that turn the chosen object axis onto the camera z axis (the dropped axis).
# For the x and z views, object +Y stays image "up".
_BASE_ROTATION: dict[ViewAxis, Rotation] = {
    "z": Rotation.identity(),
    "x": Rotation.from_euler("y", -90, degrees=True),
    "y": Rotation.from_euler("x", 90, degrees=True),
}


def _rasterize(
    vertices_2d: NDArray[np.floating],
    faces: NDArray[np.integer],
    grid_size: int,
    scale_factor: float,
    padding: int,
    placement: Placement = "center",
    rng: np.random.Generator | None = None,
) -> NDArray[np.uint8]:
    """Center, scale, flip y and fill the projected triangles (same steps as ``mesh_to_grid``).

    With ``placement="random"``, the scaled shape is then shifted by a uniform random offset
    that keeps its bounding box inside ``[padding, grid_size - 1 - padding]``.
    """
    min_coords = vertices_2d.min(axis=0)
    max_coords = vertices_2d.max(axis=0)
    center = (min_coords + max_coords) / 2

    object_radius = np.linalg.norm(vertices_2d - center, axis=1).max()
    if object_radius <= 0:
        raise ValueError(f"Invalid object radius: {object_radius}.")

    max_scale = ((grid_size - 1) / 2 - padding) / object_radius
    pixels = (vertices_2d - center) * (max_scale * scale_factor) + (grid_size - 1) / 2
    # Flip y-axis to match image coordinates
    pixels[:, 1] = grid_size - 1 - pixels[:, 1]
    if placement == "random":
        if rng is None:
            raise ValueError("placement='random' needs an rng.")
        low = padding - pixels.min(axis=0)
        high = (grid_size - 1 - padding) - pixels.max(axis=0)
        pixels = pixels + rng.uniform(low, np.maximum(low, high))
    elif placement != "center":
        raise ValueError(f"placement must be 'center' or 'random', got {placement!r}")
    pixels = np.round(pixels).astype(np.int32)

    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for face in faces:
        cv2.fillConvexPoly(mask, pixels[face], 1)
    return mask


def project_mesh_to_grid(
    mesh: trimesh.Trimesh,
    view_axis: ViewAxis,
    *,
    grid_size: int = 64,
    scale_range: tuple[float, float] = (0.6, 1.0),
    padding: int = 2,
    max_tilt_deg: float = 0.0,
    inplane_rotation_deg: float = 180.0,
    mirror: bool = True,
    placement: Placement = "center",
    rng: np.random.Generator | None = None,
) -> NDArray[np.uint8]:
    """Rasterize a mesh seen along ``view_axis`` onto a 2D occupancy grid.

    Steps:
      1. 3D: rotate the view axis onto camera z, then tilt by angles drawn uniformly from
         ``[-max_tilt_deg, max_tilt_deg]`` about camera x and y (off by default). Drop z.
      2. 2D: rotate the projected vertices by an angle drawn uniformly from
         ``[-inplane_rotation_deg, inplane_rotation_deg]``; with ``mirror``, flip x with p=0.5.
         This happens on the vertex coordinates, before rasterization.
      3. Center, scale to a random fraction (``scale_range``) of the padded grid span, fill faces.
         With ``placement="random"``, shift the shape to a random position where it still fits.

    Returns:
        mask: Array of shape (grid_size, grid_size), dtype uint8, (y, x) with y pointing down.
    """
    if view_axis not in _BASE_ROTATION:
        raise ValueError(f"view_axis must be one of {VIEW_AXES}, got {view_axis!r}")
    if grid_size <= 2 * padding + 1:
        raise ValueError(f"Grid size must be at least {2 * padding + 2} for padding.")
    if mesh.is_empty or len(mesh.faces) == 0:
        raise ValueError("Mesh must contain vertices and triangle faces.")
    if scale_range[0] <= 0 or scale_range[1] > 1 or scale_range[0] > scale_range[1]:
        raise ValueError(
            f"scale_range must satisfy 0 < low <= high <= 1, got {scale_range}"
        )

    if rng is None:
        rng = np.random.default_rng()

    tilt_angles = rng.uniform(-max_tilt_deg, max_tilt_deg, size=2)
    tilt = Rotation.from_euler("xy", tilt_angles, degrees=True)
    vertices_2d = (tilt * _BASE_ROTATION[view_axis]).apply(mesh.vertices)[:, :2]

    theta = np.deg2rad(rng.uniform(-inplane_rotation_deg, inplane_rotation_deg))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    vertices_2d = vertices_2d @ np.array([[cos_t, sin_t], [-sin_t, cos_t]])
    if mirror and rng.random() < 0.5:
        vertices_2d[:, 0] *= -1

    scale_factor = rng.uniform(scale_range[0], scale_range[1])
    return _rasterize(
        vertices_2d, mesh.faces, grid_size, scale_factor, padding, placement, rng
    )


def silhouette_area(
    mesh: trimesh.Trimesh, view_axis: ViewAxis, grid_size: int = 64
) -> int:
    """Occupied pixels of the untilted silhouette along ``view_axis`` at a fixed scale.

    ShapeNet normalized meshes fit in the unit cube, so a fixed scale keeps areas comparable
    across axes.
    """
    vertices_2d = _BASE_ROTATION[view_axis].apply(mesh.vertices)[:, :2]
    pixels = np.round((vertices_2d + 0.6) / 1.2 * (grid_size - 1)).astype(np.int32)
    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for face in mesh.faces:
        cv2.fillConvexPoly(mask, pixels[face], 1)
    return int(mask.sum())


def select_view_axis_by_area(meshes: Sequence[trimesh.Trimesh]) -> ViewAxis:
    """Majority vote over the axis with the largest silhouette area per mesh."""
    if not meshes:
        raise ValueError("Need at least one mesh to select a view axis.")
    votes = Counter(
        max(VIEW_AXES, key=lambda axis: silhouette_area(mesh, axis)) for mesh in meshes
    )
    return votes.most_common(1)[0][0]


def resolve_view_axis(
    category: str, meshes_for_auto: Sequence[trimesh.Trimesh] | None = None
) -> ViewAxis:
    """Return the view axis for a category: the hardcoded table, else the max-area fallback."""
    if category in CANONICAL_VIEW_AXIS:
        return CANONICAL_VIEW_AXIS[category]
    if not meshes_for_auto:
        raise ValueError(
            f"Category {category!r} has no canonical view axis and no meshes for the fallback."
        )
    axis = select_view_axis_by_area(meshes_for_auto)
    print(
        f"Category {category!r} has no canonical view axis; using max-area fallback "
        f"{axis!r}. Check the samples visually and add it to CANONICAL_VIEW_AXIS."
    )
    return axis
