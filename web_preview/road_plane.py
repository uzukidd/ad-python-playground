"""Project the fitted local road patch onto an RGB camera frame."""

import numpy as np
from PIL import ImageDraw

from kitti_capture.geometry import camera_matrix, intrinsics
from kitti_capture.road_plane import fit_road_plane


def _hull(points):
    points = sorted(set(map(tuple, points)))

    def half(sequence):
        result = []
        for p in sequence:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                result.pop()
            result.append(p)
        return result[:-1]

    return half(points) + half(reversed(points))


def road_polygon(frame, fov, points, tolerance):
    if frame.pose is None or not len(points):
        return []
    view = camera_matrix(frame.pose)
    plane = fit_road_plane(points, view, tolerance)
    if plane is None:
        return []
    xyz = np.asarray(points, dtype=float) @ view[:3, :3].T + view[:3, 3]
    a, b, c, d = plane
    inliers = xyz[np.abs(xyz @ plane[:3] + d) <= tolerance]
    hull = [(x, (-d - a*x - c*z) / b, z) for x, z in _hull(inliers[:, (0, 2)])]
    if len(hull) < 3:
        return []
    near = .1
    clipped = []
    for start, end in zip(hull[-1:] + hull[:-1], hull):
        if (start[2] >= near) != (end[2] >= near):
            t = (near - start[2]) / (end[2] - start[2])
            clipped.append((start[0] + t*(end[0] - start[0]), start[1] + t*(end[1] - start[1]), near))
        if end[2] >= near:
            clipped.append(end)
    if len(clipped) < 3:
        return []
    pixels = np.asarray(clipped) @ intrinsics(frame.width, frame.height, fov).T
    uv = pixels[:, :2] / pixels[:, 2, None]
    if (uv[:, 0].max() < 0 or uv[:, 0].min() >= frame.width
            or uv[:, 1].max() < 0 or uv[:, 1].min() >= frame.height):
        return []
    return list(map(tuple, uv))


def draw_road_plane(image, frame, fov, points, tolerance):
    polygon = road_polygon(frame, fov, points, tolerance)
    if not polygon:
        return False
    draw = ImageDraw.Draw(image, "RGBA")
    draw.polygon(polygon, fill=(28, 220, 171, 76))
    draw.line(polygon + polygon[:1], fill=(79, 255, 198, 235), width=2)
    return True
