#!/usr/bin/env python3
"""Measure how far off the size of a room2glb model is, using the OAK-D's stereo depth.

    python check_scale.py recordings/office office.glb

room2glb (https://github.com/ycw3/slam-ai) guesses the size of a room from its looks. The model must
have been made from this recording's video.h264, or, if it has none, from make_video.py's video.
"""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np

from make_db import clean_depth

NUMBERS = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


def read_triangles(path):
    """(n, 3, 3) corner positions of a GLB whose nodes have no transform, as room2glb writes it."""
    data = path.read_bytes()
    length, = struct.unpack_from("<I", data, 12)
    gltf, binary = json.loads(data[20:20 + length]), data[28 + length:]

    def read(index, columns):
        accessor = gltf["accessors"][index]
        view = gltf["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        kind = NUMBERS[accessor["componentType"]]
        return np.frombuffer(binary, kind, accessor["count"] * columns, start).reshape(-1, columns)

    parts = [read(p["attributes"]["POSITION"], 3)[read(p["indices"], 1).ravel().astype(int)]
             for mesh in gltf["meshes"] for p in mesh["primitives"]]
    return np.concatenate(parts).reshape(-1, 3, 3).astype(np.float64)


def sample_surface(triangles, count=1_500_000):
    rng = np.random.default_rng(0)
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    corners = triangles[rng.choice(len(areas), count, p=areas / areas.sum())]
    a, b = rng.random((2, count, 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    return corners[:, 0] + a * (corners[:, 1] - corners[:, 0]) + b * (corners[:, 2] - corners[:, 0])


def main():
    parser = argparse.ArgumentParser(description="Measure the size error of a room2glb model.")
    parser.add_argument("recording", type=Path)
    parser.add_argument("model", type=Path, help="the .glb from room2glb")
    parser.add_argument("--work", type=Path, help="room2glb's folder (default: <model>_work)")
    args = parser.parse_args()
    work = args.work or args.model.with_name(args.model.stem + "_work")

    names = sorted((p.stem for p in (args.recording / "rgb").glob("*.jpg")), key=float)
    stamps = np.array([float(n) for n in names])
    video = args.recording / "video.csv"
    video_stamps = np.loadtxt(video, ndmin=1) if video.exists() else stamps

    def depth_at(frame):
        """The depth image taken at the same moment as a video frame, or None if that one is missing."""
        if frame >= len(video_stamps):
            return None
        nearest = np.abs(stamps - video_stamps[frame]).argmin()
        return names[nearest] if abs(stamps[nearest] - video_stamps[frame]) < 0.01 else None

    frames = {f["name"]: f["frame"] for f in json.loads((work / "images/keyframes.json").read_text())
              if "frame" in f}
    cameras = [(c, depth_at(frames[c["name"]]))
               for c in json.loads((work / "cameras.json").read_text()) if c["name"] in frames]
    cameras = [(camera, name) for camera, name in cameras if name]
    fs = cv2.FileStorage(str(args.recording / "calibration.yaml"), cv2.FILE_STORAGE_READ)
    data = fs.getNode("camera_matrix").getNode("data")
    fx, cx, fy, cy = (data.at(i).real() for i in (0, 2, 4, 5))
    points = sample_surface(read_triangles(args.model))

    step = 8  # compare on a coarse grid, so that the samples leave no gaps
    ratios = []
    for camera, name in cameras[::max(1, len(cameras) // 40)]:
        depth = cv2.imread(str(args.recording / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        stereo = clean_depth(depth, fx)[step // 2::step, step // 2::step] / 1000
        pose = np.array(camera["world_to_camera"])
        x, y, z = (points @ pose[:3, :3].T + pose[:3, 3]).T
        front = z > 0.05
        x, y, z = x[front], y[front], z[front]
        u, v = fx * x / z + cx, fy * y / z + cy
        column, row = np.floor(u / step).astype(int), np.floor(v / step).astype(int)
        inside = (column >= 0) & (row >= 0) & (row < stereo.shape[0]) & (column < stereo.shape[1])
        u, v, z, row, column = (a[inside] for a in (u, v, z, row, column))
        nearest = np.full(stereo.shape, np.inf)
        np.minimum.at(nearest, (row, column), z)
        # Average the visible surface around the pixel that stereo was read at. The nearest point of
        # the whole cell would be too near wherever the surface is slanted.
        around = (np.abs(u % step - step / 2) < 1.5) & (np.abs(v % step - step / 2) < 1.5)
        around &= z < 1.05 * nearest[row, column]
        cell = row[around] * stereo.shape[1] + column[around]
        count = np.bincount(cell, minlength=stereo.size).reshape(stereo.shape)
        total = np.bincount(cell, z[around], minlength=stereo.size).reshape(stereo.shape)
        model = total / np.maximum(count, 1)
        both = (stereo > 0) & (stereo < 3) & (count > 0)
        if both.sum() > 100:
            ratios.append(np.median(stereo[both] / model[both]))
    if len(ratios) < 3:
        raise SystemExit("Too little stereo depth in common with the model to compare them.")
    scale, spread = np.median(ratios), np.percentile(ratios, [10, 90])
    print(f"Real size / model size: {scale:.3f} (from {len(ratios)} views, most between "
          f"{spread[0]:.3f} and {spread[1]:.3f})")
    if spread[1] > 1.3 * spread[0]:
        raise SystemExit("The views disagree too much to trust that. Is the model from this recording?")
    print(f"To correct it, run room2glb again with: --resume --scale {scale:.3f}")


if __name__ == "__main__":
    main()
