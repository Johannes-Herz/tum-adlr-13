import numpy as np

from tactex.typing import (
    Distance,
    Point2D,
    SignedDistanceFunction,
    SignedDistanceFunctionBuilder,
)


def _to_local(
    points: Point2D, centers: np.ndarray, angles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Move points into each shape's local frame (shift by center, rotate by -angle).

    Since rotation and translation preserve distances, an SDF evaluated on
    local coordinates of an axis-aligned, origin-centered shape is exact.

    Args:
        points: Shape (p, 2).
        centers: Shape (n, 2).
        angles: Shape (n,), counterclockwise rotation of each shape in radians.

    Returns:
        Local x and y coordinates, each of shape (n, p).
    """
    dx: np.ndarray = points[None, :, 0] - centers[:, 0, None]
    dy: np.ndarray = points[None, :, 1] - centers[:, 1, None]
    _cos, _sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    return _cos * dx + _sin * dy, -_sin * dx + _cos * dy


def circle(radii: np.ndarray, centers: np.ndarray) -> SignedDistanceFunction:
    """Build a batched signed distance function for n circles.

    Args:
        radii: Shape (n,), one radius per circle.
        centers: Shape (n, 2), one center per circle.

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """

    def sdf(points: Point2D) -> Distance:
        offsets: np.ndarray = points[None, :, :] - centers[:, None, :]
        distances: np.ndarray = np.linalg.norm(offsets, axis=-1)
        signed_distances: Distance = distances - radii[:, None]
        return signed_distances

    return sdf


def rectangle(
    sizes: np.ndarray, centers: np.ndarray, angles: np.ndarray
) -> SignedDistanceFunction:
    """Build a batched signed distance function for n rotated rectangles.

    Each point is moved into the rectangle's local frame (shifted by the
    center, rotated by the negative angle) and then evaluated against an
    axis-aligned rectangle. Since rotation preserves distances, the result
    is an exact signed distance.

    Args:
        sizes: Shape (n, 2), full width and height per rectangle.
        centers: Shape (n, 2), one center per rectangle.
        angles: Shape (n,), one rotation angle per rectangle in radians,
            counterclockwise. An angle of 0 means axis-aligned.

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """

    def sdf(points: Point2D) -> Distance:
        x, y = _to_local(points=points, centers=centers, angles=angles)
        absolute: np.ndarray = np.abs(np.stack([x, y], axis=-1))
        relative: np.ndarray = absolute - (sizes[:, None, :] / 2)

        inside_mask: np.ndarray = (relative < 0).all(axis=-1)

        signed_distances: Distance = np.where(
            inside_mask,
            np.max(relative, axis=-1),
            np.linalg.norm(np.maximum(relative, 0), axis=-1),
        )
        return signed_distances

    return sdf


def triangle(vertices: np.ndarray) -> SignedDistanceFunction:
    """Build a batched signed distance function for n triangles.

    The distance is the minimum distance from a point to the three edge
    segments, found by projecting the point onto each edge and clamping the
    projection to the segment. The sign comes from 2D cross products: a point
    is inside if it lies on the same side of all three edges. This works for
    both clockwise and counterclockwise vertex order.

    Args:
        vertices: Shape (n, 3, 2), the three corner points of each triangle.
            Triangles must be non-degenerate (no repeated vertices).

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """
    vertices = vertices[:, :, None, :]

    def sdf(points: Point2D) -> Distance:
        points = points[None, None, :, :]
        edges: np.ndarray = np.roll(vertices, -1, axis=1) - vertices
        vertices_to_points: np.ndarray = points - vertices
        cross_products: np.ndarray = (
            edges[:, :, :, 0] * vertices_to_points[:, :, :, 1]
            - edges[:, :, :, 1] * vertices_to_points[:, :, :, 0]
        )
        dot_products: np.ndarray = np.sum(edges * vertices_to_points, axis=-1)
        squared_edge_lengths: np.ndarray = np.sum(edges * edges, axis=-1)
        edge_fractions: np.ndarray = np.clip(dot_products / squared_edge_lengths, 0, 1)
        projections: np.ndarray = edge_fractions[:, :, :, None] * edges
        distances: np.ndarray = np.linalg.norm(
            vertices_to_points - projections, axis=-1
        ).min(axis=1)
        inside_mask: np.ndarray = (cross_products > 0).all(axis=1) | (
            cross_products < 0
        ).all(axis=1)
        signed_distances: Distance = np.where(inside_mask, -distances, distances)
        return signed_distances

    return sdf


def polygon(vertices: np.ndarray) -> SignedDistanceFunction:
    """Build a batched signed distance function for n simple polygons.

    Works for convex and non-convex polygons. The distance is the minimum
    distance to all edge segments; the sign comes from the even-odd rule
    (counting crossings of a horizontal ray). Edges are processed one at a
    time to keep memory at O(n * p) instead of O(n * V * p).

    Polygons with fewer vertices can be padded by repeating a vertex: the
    resulting zero-length edges do not change the result.

    Args:
        vertices: Shape (n, V, 2), the polygon vertices in order (either
            orientation). The polygon must not self-intersect.

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """
    starts: np.ndarray = vertices
    ends: np.ndarray = np.roll(vertices, -1, axis=1)

    def sdf(points: Point2D) -> Distance:
        px: np.ndarray = points[None, :, 0]
        py: np.ndarray = points[None, :, 1]
        n, num_vertices = starts.shape[0], starts.shape[1]
        min_squared: np.ndarray = np.full((n, points.shape[0]), np.inf)
        inside: np.ndarray = np.zeros((n, points.shape[0]), dtype=bool)

        for i in range(num_vertices):
            ax, ay = starts[:, i, 0, None], starts[:, i, 1, None]
            bx, by = ends[:, i, 0, None], ends[:, i, 1, None]
            ex, ey = bx - ax, by - ay
            wx, wy = px - ax, py - ay

            squared_length: np.ndarray = ex * ex + ey * ey
            safe_length: np.ndarray = np.where(squared_length > 0, squared_length, 1.0)
            t: np.ndarray = np.clip((wx * ex + wy * ey) / safe_length, 0.0, 1.0)
            dx, dy = wx - t * ex, wy - t * ey
            np.minimum(min_squared, dx * dx + dy * dy, out=min_squared)

            crosses: np.ndarray = (ay > py) != (by > py)
            safe_ey: np.ndarray = np.where(ey != 0, ey, 1.0)
            x_intersect: np.ndarray = ax + (py - ay) * ex / safe_ey
            inside ^= crosses & (px < x_intersect)

        distances: np.ndarray = np.sqrt(min_squared)
        signed_distances: Distance = np.where(inside, -distances, distances)
        return signed_distances

    return sdf


def capsule(
    centers: np.ndarray,
    half_lengths: np.ndarray,
    radii: np.ndarray,
    angles: np.ndarray,
) -> SignedDistanceFunction:
    """Build a batched signed distance function for n capsules (stadiums).

    A capsule is the set of points within `radius` of a line segment. In the
    local frame the segment runs along the x-axis from -half_length to
    +half_length.

    Args:
        centers: Shape (n, 2), segment midpoints.
        half_lengths: Shape (n,), half length of the straight segment.
        radii: Shape (n,), capsule radius (half thickness).
        angles: Shape (n,), counterclockwise rotation in radians.

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """

    def sdf(points: Point2D) -> Distance:
        x, y = _to_local(points=points, centers=centers, angles=angles)
        qx: np.ndarray = np.maximum(np.abs(x) - half_lengths[:, None], 0.0)
        signed_distances: Distance = np.hypot(qx, y) - radii[:, None]
        return signed_distances

    return sdf


def ellipse(
    centers: np.ndarray,
    semi_axes: np.ndarray,
    angles: np.ndarray,
    num_iterations: int = 4,
) -> SignedDistanceFunction:
    """Build a batched signed distance function for n rotated ellipses.

    The closest boundary point is found with a few iterations of a
    trigonometry-free evolute-based method, which converges very quickly;
    the sign comes from the implicit equation (x/a)^2 + (y/b)^2 <= 1.

    Args:
        centers: Shape (n, 2).
        semi_axes: Shape (n, 2), semi-axis lengths (a, b) along local x and y.
        angles: Shape (n,), counterclockwise rotation in radians.
        num_iterations: Number of refinement iterations.

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """
    a: np.ndarray = semi_axes[:, 0, None]
    b: np.ndarray = semi_axes[:, 1, None]

    def sdf(points: Point2D) -> Distance:
        x, y = _to_local(points=points, centers=centers, angles=angles)
        px, py = np.abs(x), np.abs(y)
        tx: np.ndarray = np.full_like(px, np.sqrt(0.5))
        ty: np.ndarray = np.full_like(py, np.sqrt(0.5))
        for _ in range(num_iterations):
            ex: np.ndarray = (a * a - b * b) * tx**3 / a
            ey: np.ndarray = (b * b - a * a) * ty**3 / b
            r: np.ndarray = np.hypot(a * tx - ex, b * ty - ey)
            qx, qy = px - ex, py - ey
            q: np.ndarray = np.maximum(np.hypot(qx, qy), 1e-12)
            tx = np.clip((qx * r / q + ex) / a, 0.0, 1.0)
            ty = np.clip((qy * r / q + ey) / b, 0.0, 1.0)
            t: np.ndarray = np.maximum(np.hypot(tx, ty), 1e-12)
            tx, ty = tx / t, ty / t
        distances: np.ndarray = np.hypot(px - a * tx, py - b * ty)
        inside: np.ndarray = (x / a) ** 2 + (y / b) ** 2 < 1.0
        signed_distances: Distance = np.where(inside, -distances, distances)
        return signed_distances

    return sdf


def arc(
    centers: np.ndarray,
    radii: np.ndarray,
    thicknesses: np.ndarray,
    apertures: np.ndarray,
    angles: np.ndarray,
) -> SignedDistanceFunction:
    """Build a batched signed distance function for n thick arcs with round caps.

    In the local frame the arc is symmetric around the +y axis and covers
    the angular range [-aperture/2, aperture/2] measured from +y. An
    aperture of 2*pi gives a closed ring (annulus).

    Args:
        centers: Shape (n, 2), arc circle centers.
        radii: Shape (n,), radius of the arc centerline.
        thicknesses: Shape (n,), full width of the arc band.
        apertures: Shape (n,), covered angle in radians, in (0, 2*pi].
        angles: Shape (n,), counterclockwise rotation in radians.

    Returns:
        A function mapping points of shape (p, 2) to signed distances of
        shape (n, p): negative inside, zero on the boundary, positive outside.
    """
    half_apertures: np.ndarray = apertures / 2
    sin_a: np.ndarray = np.sin(half_apertures)[:, None]
    cos_a: np.ndarray = np.cos(half_apertures)[:, None]

    def sdf(points: Point2D) -> Distance:
        x, y = _to_local(points=points, centers=centers, angles=angles)
        x = np.abs(x)
        r: np.ndarray = radii[:, None]
        beyond_cap: np.ndarray = cos_a * x > sin_a * y
        to_cap: np.ndarray = np.hypot(x - sin_a * r, y - cos_a * r)
        to_ring: np.ndarray = np.abs(np.hypot(x, y) - r)
        signed_distances: Distance = (
            np.where(beyond_cap, to_cap, to_ring) - thicknesses[:, None] / 2
        )
        return signed_distances

    return sdf


REGISTRY: dict[str, SignedDistanceFunctionBuilder] = {
    "circle": circle,
    "rectangle": rectangle,
    "triangle": triangle,
    "polygon": polygon,
    "capsule": capsule,
    "blob": polygon,  # blobs are sampled as finely discretized star-shaped polygons
    "ellipse": ellipse,
    "arc": arc,
}
