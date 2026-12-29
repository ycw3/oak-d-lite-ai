#!/usr/bin/env python3
"""Measure what is wrong with a recording whose model looks broken.

    python check_scan.py recordings/office

Prints how much depth there is, how noisy it is, whether it lines up with the colour image, and (if
there is a map.db) how well neighbouring photos in the map agree. Writes check.jpg to look at.
"""
import argparse
import sqlite3
from pathlib import Path

import cv2
import numpy as np


def load(recording, name):
    colour = cv2.imread(str(recording / "rgb" / f"{name}.jpg"))
    depth = cv2.imread(str(recording / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    return colour, None if depth is None else depth.astype(np.float32) / 1000


def gradient(colour):
    gray = cv2.GaussianBlur(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    return np.minimum(cv2.magnitude(cv2.Sobel(gray, 5, 1, 0), cv2.Sobel(gray, 5, 0, 1)), 80)


def depth_edges(depth):
    """Where near and far measurements meet: the outlines of objects."""
    kernel = np.ones((7, 7), np.uint8)
    far = cv2.dilate(depth, kernel)
    near = cv2.erode(np.where(depth > 0, depth, 1e3).astype(np.float32), kernel)
    return ((near < 100) & (far > 1.12 * near)).astype(np.float32)


def noise(depth, focal, size=16):
    """How far depth strays from flat, in pixels of stereo disparity, for each small patch."""
    y, x = np.mgrid[:size, :size]
    residuals = []
    for top in range(0, depth.shape[0] - size + 1, size):
        for left in range(0, depth.shape[1] - size + 1, size):
            patch = depth[top:top + size, left:left + size]
            valid = patch > 0
            if valid.sum() < 0.6 * size * size:
                continue
            plane = np.column_stack([x[valid], y[valid], np.ones(valid.sum())])
            disparity = focal * 0.075 / patch[valid]  # 7.5 cm between the stereo cameras
            fit = np.linalg.lstsq(plane, disparity, rcond=None)[0]
            residuals.append(np.sqrt(np.mean((plane @ fit - disparity) ** 2)))
    return residuals


def shift(correlation, reach=48):
    """Position of the peak, as how far depth sits to the right of and below the colour image."""
    window = np.roll(correlation, (reach, reach), (0, 1))[:2 * reach + 1, :2 * reach + 1]
    row, column = np.unravel_index(cv2.GaussianBlur(window, (0, 0), 2).argmax(), window.shape)
    return reach - column, reach - row


def neighbour_errors(recording, K, names):
    """Pixels between where the map says a point of one photo is in the next, and where it is."""
    db = sqlite3.connect(f"file:{recording / 'map.db'}?mode=ro", uri=True)
    rows = db.execute("SELECT stamp, pose FROM Node WHERE pose IS NOT NULL ORDER BY id").fetchall()
    base_from_optical = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
    stamps, nodes = np.array([float(n) for n in names]), []
    for stamp, pose in rows:
        nearest = np.abs(stamps - stamp).argmin()
        if len(pose) == 48 and abs(stamps[nearest] - stamp) < 0.005:
            pose = np.vstack([np.frombuffer(pose, np.float32).reshape(3, 4), [0, 0, 0, 1]])
            if np.any(pose[:3, :3]):
                nodes.append((names[nearest], pose @ base_from_optical))
    errors = []
    for (name_a, pose_a), (name_b, pose_b) in zip(nodes, nodes[1:]):
        (a, depth), (b, _) = load(recording, name_a), load(recording, name_b)
        a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (a, b))
        corners = cv2.goodFeaturesToTrack(a, 400, 0.01, 8, mask=(depth > 0).astype(np.uint8))
        if corners is None:
            continue
        u, v = corners[:, 0].T
        z = depth[v.astype(int), u.astype(int)]
        points = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, np.ones(len(z))])
        points = (np.linalg.inv(pose_b) @ pose_a @ points)[:3]
        seen = points[2] > 0.1
        expected = (K @ points)[:2, seen] / points[2, seen]
        expected = expected.T.astype(np.float32)[:, None]
        found, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners[seen], expected.copy(), winSize=(25, 25),
                                                maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, found, corners[seen].copy(), winSize=(25, 25),
                                                maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (ok[:, 0] & ok2[:, 0]).astype(bool) & (np.abs(back - corners[seen]).max((1, 2)) < 1)
        errors += np.linalg.norm(found - expected, axis=2)[good, 0].tolist()
    return errors, len(nodes)


def main():
    parser = argparse.ArgumentParser(description="Measure what is wrong with a recording.")
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    recording = args.recording
    names = sorted((p.stem for p in (recording / "depth").glob("*.png")), key=float)
    if not names:
        parser.error(f"no depth images in {recording}")
    fs = cv2.FileStorage(str(recording / "calibration.yaml"), cv2.FILE_STORAGE_READ)
    data = fs.getNode("camera_matrix").getNode("data")
    K = np.array([data.at(i).real() for i in range(9)]).reshape(3, 3)

    if (recording / "info.json").exists():
        print((recording / "info.json").read_text().strip())
    print(f"focal length {K[0, 0]:.0f} {K[1, 1]:.0f}, centre {K[0, 2]:.0f} {K[1, 2]:.0f}")

    covered, distances, residuals, blur, rows = [], [], [], [], []
    left = right = 0
    sample = names[::max(1, len(names) // 80)]
    for i, name in enumerate(sample):
        colour, depth = load(recording, name)
        if colour is None or depth is None:
            continue
        edges, strength = depth_edges(depth), gradient(colour)
        covered.append((depth > 0).mean())
        distances.append(depth[depth > 0][::50])
        blur.append(cv2.Laplacian(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if i % 4 == 0:
            residuals += noise(depth, K[0, 0])
        spectrum = np.fft.rfft2(strength - strength.mean())
        for side in (0, 1):
            half = edges.copy()
            middle = half.shape[1] // 2
            half[:, middle:] *= side
            half[:, :middle] *= 1 - side
            part = np.fft.irfft2(spectrum * np.conj(np.fft.rfft2(half - half.mean())), half.shape)
            left, right = (left, right + part) if side else (left + part, right)
        if i % max(1, len(sample) // 4) == max(1, len(sample) // 4) // 2 and len(rows) < 4:
            scaled = np.clip((depth - 0.3) / 2.7 * 255, 0, 255).astype(np.uint8)
            picture = cv2.applyColorMap(255 - scaled, cv2.COLORMAP_TURBO)
            picture[depth == 0] = 0
            outline = colour.copy()
            outline[edges > 0] = (0, 0, 255)
            rows.append(np.hstack([colour, picture, outline]))

    distances = np.concatenate(distances)
    print(f"Depth: {100 * np.mean(covered):.0f}% of pixels measured", end="")
    if len(distances):
        print(f", half within {np.median(distances):.2f} m, {100 * np.mean(distances > 3):.0f}% beyond 3 m")
    else:
        print()
    print(f"Depth noise: {np.median(residuals):.2f} px of disparity ({len(residuals)} patches)"
          if residuals else "Depth noise: too little depth to tell")
    if np.ndim(left):
        (x, y), (x_left, _), (x_right, _) = shift(left + right), shift(left), shift(right)
        print(f"Depth against colour: {x:+d} px right, {y:+d} px down "
              f"(left half {x_left:+d}, right half {x_right:+d})")
    print(f"Sharpness: {np.median(blur):.0f}, blurriest tenth {np.percentile(blur, 10):.0f}")
    if (recording / "map.db").exists():
        errors, nodes = neighbour_errors(recording, K, names)
        if errors:
            print(f"Map: {nodes} photos. Neighbours disagree by {np.median(errors):.1f} px, "
                  f"worst tenth {np.percentile(errors, 90):.1f} px")
    sheet = cv2.resize(np.vstack(rows), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(recording / "check.jpg"), sheet)
    print(f"Wrote {recording / 'check.jpg'}: colour, depth (red = near, blue = 3 m, black = none), and "
          "the outlines found in depth drawn over the colour in red")


if __name__ == "__main__":
    main()
