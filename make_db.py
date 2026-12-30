#!/usr/bin/env python3
"""Pack a recording from record.py into one RTAB-Map database of raw frames.

The result has images, calibration, time stamps and gravity, but no poses and no map yet. Depth is
cleaned on the way: stereo guesses on blank surfaces, and a mesh goes through every wrong point.
RTAB-Map computes those from it, either headless:

    rtabmap-reprocess -odom raw.db map.db

or in the GUI with the "Database" source and "Ignore odometry" ticked.
"""
import argparse
import json
import sqlite3
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# RTAB-Map 0.20 schema (corelib/src/resources/backward_compatibility/DatabaseSchema_0_20_0.sql).
# RTAB-Map opens databases from older versions, so this works with any release since 0.20.
SCHEMA_VERSION = (0, 20, 0)
SCHEMA = """
CREATE TABLE Node (id INTEGER PRIMARY KEY NOT NULL, map_id INTEGER NOT NULL, weight INTEGER,
    stamp FLOAT, pose BLOB, ground_truth_pose BLOB, velocity BLOB, label TEXT, gps BLOB,
    env_sensors BLOB, time_enter DATE);
CREATE TABLE Data (id INTEGER PRIMARY KEY NOT NULL, image BLOB, depth BLOB, calibration BLOB,
    scan BLOB, scan_info BLOB, ground_cells BLOB, obstacle_cells BLOB, empty_cells BLOB,
    cell_size FLOAT, view_point_x FLOAT, view_point_y FLOAT, view_point_z FLOAT, user_data BLOB,
    time_enter DATE);
CREATE TABLE Link (from_id INTEGER NOT NULL, to_id INTEGER NOT NULL, type INTEGER NOT NULL,
    information_matrix BLOB NOT NULL, transform BLOB, user_data BLOB);
CREATE TABLE Word (id INTEGER PRIMARY KEY NOT NULL, descriptor_size INTEGER NOT NULL,
    descriptor BLOB NOT NULL, time_enter DATE);
CREATE TABLE Feature (node_id INTEGER NOT NULL, word_id INTEGER NOT NULL, pos_x FLOAT NOT NULL,
    pos_y FLOAT NOT NULL, size INTEGER NOT NULL, dir FLOAT NOT NULL, response FLOAT NOT NULL,
    octave INTEGER NOT NULL, depth_x FLOAT, depth_y FLOAT, depth_z FLOAT, descriptor_size INTEGER,
    descriptor BLOB);
CREATE TABLE GlobalDescriptor (node_id INTEGER NOT NULL, type INTEGER NOT NULL, info BLOB,
    data BLOB NOT NULL);
CREATE TABLE Info (STM_size INTEGER, last_sign_added INTEGER, process_mem_used INTEGER,
    database_mem_used INTEGER, dictionary_size INTEGER, parameters TEXT, time_enter DATE);
CREATE TABLE Statistics (id INTEGER NOT NULL, stamp FLOAT, data BLOB, wm_state BLOB);
CREATE TABLE Admin (version TEXT, preview_image BLOB, opt_cloud BLOB, opt_ids BLOB, opt_poses BLOB,
    opt_last_localization BLOB, opt_polygons_size INTEGER, opt_polygons BLOB, opt_tex_coords BLOB,
    opt_tex_materials BLOB, opt_map BLOB, opt_map_x_min FLOAT, opt_map_y_min FLOAT,
    opt_map_resolution FLOAT, time_enter DATE);
CREATE INDEX IDX_Feature_node_id ON Feature (node_id);
CREATE INDEX IDX_GlobalDescriptor_node_id ON GlobalDescriptor (node_id);
CREATE INDEX IDX_Link_from_id ON Link (from_id);
CREATE UNIQUE INDEX IDX_node_label ON Node (label);
CREATE UNIQUE INDEX IDX_Statistics_id ON Statistics (id);
"""
GRAVITY_LINK = 9  # rtabmap::Link::kGravity
BASELINE = 0.075  # metres between the OAK-D Lite's stereo cameras


def pack_calibration(path):
    """calibration.yaml -> the binary layout of rtabmap::CameraModel::serialize()."""
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)

    def matrix(name):
        data = fs.getNode(name).getNode("data")
        return [data.at(i).real() for i in range(data.size())]

    size = [int(fs.getNode(n).real()) for n in ("image_width", "image_height")]
    doubles = [matrix(n) for n in ("camera_matrix", "distortion_coefficients",
                                   "rectification_matrix", "projection_matrix")]
    local_transform = matrix("local_transform")
    header = [*SCHEMA_VERSION, 0, *size, *map(len, doubles), len(local_transform)]
    values = [v for m in doubles for v in m]
    return struct.pack(f"={len(header)}i{len(values)}d{len(local_transform)}f",
                       *header, *values, *local_transform)


def clean_depth(depth_mm, focal, window=31, tolerance=1.5, plane_window=15):
    """Removes depth its surroundings disagree with, and fills small gaps in smooth surfaces.

    Works on disparity (pixels between the stereo images), where errors are the same size at any
    distance. `tolerance` is in those pixels.
    """
    def mean(image, size):
        return cv2.boxFilter(image, cv2.CV_32F, (size, size), borderType=cv2.BORDER_CONSTANT)

    scale = focal * BASELINE * 1000
    measured = depth_mm > scale / 200  # the camera can't match things closer than about 0.2 m
    if not measured.any():
        return np.zeros_like(depth_mm)
    disparity = np.where(measured, scale / np.maximum(depth_mm, 1), 0).astype(np.float32)

    # Keep a pixel if most of the measurements around it say about the same.
    level = np.where(measured, disparity / tolerance, -2).astype(np.int32)
    counts = [mean((level == i).astype(np.float32), window) for i in range(level.max() + 1)]
    counts = [np.zeros_like(disparity), *counts, np.zeros_like(disparity)]
    agree = np.zeros_like(disparity)
    for i in range(level.max() + 1):
        here = level == i
        agree[here] = (counts[i][here] + counts[i + 1][here] + counts[i + 2][here])
    keep = measured & (agree > 0.65 * mean(measured.astype(np.float32), window)) & (agree > 0.1)

    # Fit a plane to what was kept around each pixel, and use it where the fit is good.
    height, width = disparity.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    x, y = (x - width / 2) / 100, (y - height / 2) / 100
    weight = keep.astype(np.float32)
    kept = disparity * weight
    share = mean(weight, plane_window)

    def average(values):
        return mean(values, plane_window).astype(np.float64) / np.maximum(share, 1e-6)

    mx, my, md = average(weight * x), average(weight * y), average(kept)
    xx, yy = average(weight * x * x) - mx**2 + 1e-6, average(weight * y * y) - my**2 + 1e-6
    xy, xd = average(weight * x * y) - mx * my, average(kept * x) - mx * md
    yd, dd = average(kept * y) - my * md, average(kept * disparity) - md**2
    determinant = xx * yy - xy**2
    slope_x, slope_y = (yy * xd - xy * yd) / determinant, (xx * yd - xy * xd) / determinant
    error = np.sqrt(np.maximum(dd - slope_x * xd - slope_y * yd, 0))
    plane = md + slope_x * (x - mx) + slope_y * (y - my)
    surrounded = np.hypot(x - mx, y - my) < plane_window / 400  # not past the edge of the surface
    smooth = (share > 0.22) & (error < 0.6) & surrounded & (plane > 0.5)

    result = np.where(smooth, plane, kept)
    return np.where(result > 0, scale / np.maximum(result, 0.1), 0).clip(0, 65535).astype(np.uint16)


def orientations(imu_csv, base_from_imu, stamps, gain=0.5):
    """Camera rig orientation (z up) at each stamp.

    Integrates the gyro, and slowly pulls "up" towards what the accelerometer measures.
    """
    imu = np.loadtxt(imu_csv, delimiter=",", ndmin=2)
    t = imu[:, 0] * 1e-9
    gyro, accel = imu[:, 1:4] @ base_from_imu.T, imu[:, 4:7] @ base_from_imu.T

    def tilt_correction(up):  # rotation vector that turns unit vector `up` towards +z
        return np.cross(up, [0, 0, 1])

    # Start from the average of the first half second, with zero yaw.
    up = accel[t <= t[0] + 0.5].mean(axis=0)
    up /= np.linalg.norm(up)
    axis = tilt_correction(up)
    sin = np.linalg.norm(axis)
    angle = np.arctan2(sin, up[2])
    R = cv2.Rodrigues(axis / sin * angle if sin > 1e-9 else np.zeros(3))[0]
    print(f"Gravity from IMU: camera started {np.degrees(angle):.0f} deg away from level.")

    history = np.empty((len(t), 3, 3))
    for i in range(len(t)):
        dt = min(t[i] - t[i - 1], 0.1) if i else 0.0
        R = R @ cv2.Rodrigues(gyro[i] * dt)[0]
        g = np.linalg.norm(accel[i])
        if 9.0 < g < 10.6:  # otherwise the camera is accelerating and this isn't just gravity
            R = cv2.Rodrigues(tilt_correction(R @ accel[i] / g) * gain * dt)[0] @ R
        history[i] = R
    after = np.clip(np.searchsorted(t, stamps), 1, len(t) - 1)
    nearest = after - (stamps - t[after - 1] < t[after] - stamps)
    return history[nearest]


def main():
    parser = argparse.ArgumentParser(description="Pack a recording into an RTAB-Map database.")
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", nargs="?", type=Path, help="default: <recording>/raw.db")
    parser.add_argument("--raw-depth", action="store_true", help="don't clean the depth images")
    args = parser.parse_args()
    output = args.output or args.recording / "raw.db"
    if output.exists():
        parser.error(f"{output} already exists, delete it first")

    names = sorted((p.stem for p in (args.recording / "rgb").glob("*.jpg")), key=float)
    # A recording that was killed mid-write can end with an rgb image without its depth.
    names = [n for n in names if (args.recording / "depth" / f"{n}.png").exists()]
    if not names:
        parser.error(f"no rgb/depth pairs in {args.recording}")
    stamps = np.array([float(n) for n in names])
    calibration = pack_calibration(args.recording / "calibration.yaml")

    gravity = None
    if (args.recording / "imu.csv").exists():
        info = json.loads((args.recording / "info.json").read_text())
        base_from_imu = np.array(info["imu_local_transform"]).reshape(3, 4)[:, :3]
        gravity = orientations(args.recording / "imu.csv", base_from_imu, stamps)
    else:
        print("No IMU data: the map will be tilted by however the camera was held at the start. "
              "make_glb.py levels it.")

    fs = cv2.FileStorage(str(args.recording / "calibration.yaml"), cv2.FILE_STORAGE_READ)
    focal = fs.getNode("camera_matrix").getNode("data").at(0).real()

    def read_depth(name):
        path = args.recording / "depth" / f"{name}.png"
        if args.raw_depth:
            return path.read_bytes(), 0, 0
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cleaned = clean_depth(depth, focal)
        png = cv2.imencode(".png", cleaned, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        return png, np.count_nonzero(depth) / depth.size, np.count_nonzero(cleaned) / depth.size

    if not args.raw_depth:
        print(f"Cleaning {len(names)} depth images...")
    coverage = []
    db = sqlite3.connect(output)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO Admin (version) VALUES (?)", (".".join(map(str, SCHEMA_VERSION)),))
    # In batches, so that a long recording doesn't have to fit in memory.
    with ThreadPoolExecutor() as pool:
        depths = (depth for start in range(0, len(names), 64)
                  for depth in pool.map(read_depth, names[start:start + 64]))
        for i, (name, (depth, *covered)) in enumerate(zip(names, depths)):
            coverage.append(covered)
            node = i + 1
            db.execute("INSERT INTO Node (id, map_id, weight, stamp) VALUES (?, 0, 0, ?)",
                       (node, stamps[i]))
            # RTAB-Map stores images as encoded files, so the colour can go in untouched.
            db.execute("INSERT INTO Data (id, image, depth, calibration) VALUES (?, ?, ?, ?)",
                       (node, (args.recording / "rgb" / f"{name}.jpg").read_bytes(),
                        depth, calibration))
            if gravity is not None:
                transform = np.hstack([gravity[i], np.zeros((3, 1))]).astype(np.float32)
                db.execute("INSERT INTO Link (from_id, to_id, type, information_matrix, transform) "
                           "VALUES (?, ?, ?, ?, ?)",
                           (node, node, GRAVITY_LINK, np.eye(6).tobytes(), transform.tobytes()))
    db.commit()
    db.close()

    if not args.raw_depth:
        before, after = 100 * np.mean(coverage, axis=0)
        print(f"Depth covers {after:.0f}% of the picture ({before:.0f}% before cleaning).")
    print(f"Wrote {output} ({len(names)} frames).")
    print(f"Next: rtabmap-reprocess -odom {output} {output.with_name('map.db')}")


if __name__ == "__main__":
    main()
