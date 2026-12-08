"""Depth-camera decoding and the eight-corner visibility heuristic."""

import numpy as np


def decode_depth(frame):
    """Decode CARLA's raw BGRA depth (planar meters), once per sample."""
    bgra = np.frombuffer(frame.bgra, dtype=np.uint8).reshape(frame.height, frame.width, 4)
    b, g, r, _ = bgra.transpose(2, 0, 1)
    return (r + g * np.float32(256) + b * np.float32(65536)) * np.float32(1000 / 16777215)


def corner_visibility(corners, k, depth, max_depth, tolerance, near):
    """Return (visible, outside, tested) for KITTI camera-space corners."""
    height, width = depth.shape
    visible = outside = tested = 0
    for corner in corners:
        z = corner[2]
        if not near <= z < max_depth:
            outside += 1
            continue
        u, v = (k @ corner)[:2] / z
        if not (0 <= u < width and 0 <= v < height):
            outside += 1
            continue
        x, y = int(u), int(v)
        neighbours = [depth[y + dy, x + dx] for dy in (-1, 1) for dx in (-1, 1)
                      if 0 <= y + dy < height and 0 <= x + dx < width]
        valid = [value for value in neighbours if np.isfinite(value) and value > 0]
        if valid:
            tested += 1
            visible += any(value + tolerance >= z for value in valid)
    return visible, outside, tested
