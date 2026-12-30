#!/usr/bin/env python3
"""Record an OAK-D Lite into a folder that RTAB-Map can read.

    <recording>/rgb/<stamp>.jpg      undistorted colour image
    <recording>/depth/<stamp>.png    16-bit depth in mm, registered to the colour image
    <recording>/calibration.yaml     colour camera intrinsics (RTAB-Map/ROS format)
    <recording>/imu.csv              raw gyro + accelerometer (EuRoC format)
    <recording>/info.json            device details and the IMU mounting transform
    <recording>/video.h264           1080p colour video, for room2glb and similar tools
    <recording>/video.csv            capture time of each video frame, in seconds

An rgb/depth pair shares its file name, which is the capture time in seconds.
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

RGB = dai.CameraBoardSocket.CAM_A
LEFT = dai.CameraBoardSocket.CAM_B
RIGHT = dai.CameraBoardSocket.CAM_C
SIZE = (640, 480)  # native resolution of the OAK-D Lite's stereo pair
IMU_HZ = 200
VIDEO_SIZE = (1920, 1080)
VIDEO_BITRATE = 30_000_000  # about 4 MB/s, which also fits through USB 2

# RTAB-Map's robot frame is x forward, y left, z up; camera frames are x right, y down, z forward.
BASE_FROM_OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])

# Used when the device's EEPROM has no IMU extrinsics. Metres, from
# https://github.com/luxonis/depthai-boards/blob/main/boards/OAK-D-LITE.json (BMI270 -> CAM_A)
OPTICAL_FROM_BMI270 = np.array(
    [[1, 0, 0, -0.0315], [0, -1, 0, 0.006439], [0, 0, -1, -0.002], [0, 0, 0, 1]]
)


class Recording:
    """Writes the files. Knows nothing about DepthAI."""

    def __init__(self, path):
        self.path = Path(path)
        (self.path / "rgb").mkdir(parents=True)
        (self.path / "depth").mkdir()
        self.frames = 0
        self._imu_file = None
        self._last_imu_ns = 0
        self.video_frames = 0
        self._video_file = None
        self._video_headers = b""

    def write_calibration(self, K, size):
        def matrix(name, m):
            m = np.asarray(m, dtype=float)
            data = ", ".join(repr(float(v)) for v in m.ravel())
            return f"{name}:\n   rows: {m.shape[0]}\n   cols: {m.shape[1]}\n   data: [ {data} ]\n"

        K = np.asarray(K, dtype=float)
        (self.path / "calibration.yaml").write_text(
            "%YAML:1.0\n---\n"
            "camera_name: calibration\n"
            f"image_width: {size[0]}\nimage_height: {size[1]}\n"
            + matrix("camera_matrix", K)
            + "distortion_model: plumb_bob\n"
            + matrix("distortion_coefficients", np.zeros((1, 5)))  # images are already undistorted
            + matrix("rectification_matrix", np.eye(3))
            + matrix("projection_matrix", np.hstack([K, np.zeros((3, 1))]))
            + matrix("local_transform", BASE_FROM_OPTICAL[:3])
        )

    def write_info(self, **info):
        (self.path / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    def add_frame(self, stamp, bgr, depth_mm):
        if depth_mm.dtype != np.uint16 or depth_mm.shape != bgr.shape[:2]:
            raise ValueError(
                f"expected uint16 depth registered to the {bgr.shape[:2]} colour image, "
                f"got {depth_mm.dtype} {depth_mm.shape}"
            )
        name = f"{stamp:.6f}"
        ok = cv2.imwrite(
            str(self.path / "rgb" / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]
        ) and cv2.imwrite(
            str(self.path / "depth" / f"{name}.png"), depth_mm, [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
        if not ok:
            raise OSError(f"could not write frame {name} to {self.path} (disk full?)")
        self.frames += 1

    def add_imu(self, stamp, gyro, accel):
        if self._imu_file is None:
            self._imu_file = open(self.path / "imu.csv", "w", newline="")
            self._imu_csv = csv.writer(self._imu_file)
            self._imu_csv.writerow(
                ["#timestamp [ns]", "w_x [rad/s]", "w_y", "w_z", "a_x [m/s^2]", "a_y", "a_z"]
            )
        ns = round(stamp * 1e9)
        if ns > self._last_imu_ns:
            self._imu_csv.writerow([ns, *gyro, *accel])
            self._last_imu_ns = ns

    def add_video(self, stamp, data):
        """Appends one H.264 picture as the camera encoded it. Call it from the start of the stream.

        Writing begins at the first picture that can be decoded on its own after the first frame.
        """
        parts = {}  # where each kind of H.264 unit starts: 7 = stream headers, 5 = complete picture
        for start in re.finditer(rb"\x00\x00\x01(.)", data[:1024], re.DOTALL):
            parts.setdefault(start[1][0] & 31, start.start())
        if 7 in parts:
            self._video_headers = data[:parts.get(5, len(data))]
        if self._video_file is None:
            if self.frames == 0 or 5 not in parts:
                return
            self._video_file = open(self.path / "video.h264", "wb")
            self._video_stamps = open(self.path / "video.csv", "w")
            if 7 not in parts:
                self._video_file.write(self._video_headers)
        self._video_file.write(data)
        self._video_stamps.write(f"{stamp:.6f}\n")
        self.video_frames += 1

    def close(self):
        if self._imu_file is not None:
            self._imu_file.close()
        if self._video_file is not None:
            self._video_file.close()
            self._video_stamps.close()


def widest_mode(camera, fps, minimum=(0, 0)):
    """The colour sensor mode that sees the most, so our 4:3 image isn't cut from a 16:9 one.

    Modes smaller than `minimum` are only used if there is nothing else.
    """
    modes = [
        m for m in camera.configs
        if m.type == dai.CameraSensorType.COLOR and not m.hfr and m.minFps <= fps <= m.maxFps
    ]
    if not modes:
        return None  # let DepthAI choose
    modes = [m for m in modes if m.width >= minimum[0] and m.height >= minimum[1]] or modes
    best = max(modes, key=lambda m: (m.fov.width * m.fov.height, -m.width * m.height))
    return best.width, best.height


def imu_to_base(calib):
    try:
        optical_from_imu = np.array(
            calib.getImuToCameraExtrinsics(RGB, unit=dai.LengthUnit.METER), dtype=float
        )
        if abs(np.linalg.det(optical_from_imu[:3, :3]) - 1) < 0.01:
            return BASE_FROM_OPTICAL @ optical_from_imu, "device EEPROM"
    except RuntimeError:  # "IMU calibration data is not available on device yet."
        pass
    return BASE_FROM_OPTICAL @ OPTICAL_FROM_BMI270, "OAK-D Lite board spec"


def build_pipeline(pipeline, device, calib, fps, confidence, video):
    """Returns queues of synced rgb+depth, of IMU packets and of encoded video (None if there is none)."""
    camera = next(c for c in device.getConnectedCameraFeatures() if c.socket == RGB)
    rgb = pipeline.create(dai.node.Camera).build(
        RGB, widest_mode(camera, fps, VIDEO_SIZE if video else (0, 0)), fps)
    if camera.hasAutofocus and calib.getLensPosition(RGB) > 0:
        # Focusing moves the lens and changes the intrinsics: hold the position it was calibrated at.
        rgb.initialControl.setManualFocus(calib.getLensPosition(RGB))
    rgb_out = rgb.requestOutput(SIZE, fps=fps, enableUndistortion=True)

    stereo = pipeline.create(dai.node.StereoDepth)
    for socket, port in ((LEFT, stereo.left), (RIGHT, stereo.right)):
        mono = pipeline.create(dai.node.Camera).build(socket, sensorFps=fps)
        mono.requestOutput(SIZE, fps=fps).link(port)
    stereo.setLeftRightCheck(True)  # drops occluded pixels; required to align depth to rgb
    stereo.setSubpixel(True)  # finer depth steps beyond ~1 m
    stereo.setRectifyEdgeFillColor(0)
    # DepthAI 3 keeps matches ABOVE this. (It was the other way round in DepthAI 2.)
    stereo.initialConfig.setConfidenceThreshold(confidence)
    rgb_out.link(stereo.inputAlignTo)

    sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(timedelta(seconds=0.5 / fps))
    rgb_out.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])
    frames = sync.out.createOutputQueue(maxSize=15, blocking=False)

    encoded = None
    if video:
        # Not undistorted: room2glb and the like work out the lens themselves. Encoded on the camera,
        # because raw 1080p is over 90 MB/s at 30 fps, far more than USB 2 carries.
        big = rgb.requestOutput(VIDEO_SIZE, type=dai.ImgFrame.Type.NV12, fps=fps)
        encoder = pipeline.create(dai.node.VideoEncoder).build(
            big, bitrate=VIDEO_BITRATE, frameRate=fps, keyframeFrequency=max(1, round(fps / 2)),
            profile=dai.VideoEncoderProperties.Profile.H264_HIGH)
        # Losing one packet would spoil the video until the next keyframe, so leave plenty of room.
        encoded = encoder.out.createOutputQueue(maxSize=300, blocking=False)

    if device.getConnectedIMU() in ("", "NONE"):  # early Kickstarter units have no IMU
        return frames, None, encoded
    imu = pipeline.create(dai.node.IMU)
    imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW], IMU_HZ)
    imu.setBatchReportThreshold(5)
    imu.setMaxBatchReports(20)
    return frames, imu.out.createOutputQueue(maxSize=200, blocking=False), encoded


def seconds(message):
    return message.getTimestampDevice().total_seconds()


def record(pipeline, frames, imu, video, recording, duration, warmup, preview):
    """Runs until 'q', Ctrl-C or `duration`.

    Returns (first stamp, last stamp, worst rgb/depth gap, average share of pixels with depth).
    """
    first = last = to_epoch = started = None
    worst_gap = 0.0
    covered = []
    try:
        while pipeline.isRunning():
            group = frames.get()
            rgb, depth = group["rgb"], group["depth"]
            if started is None:
                # Images and IMU share the device clock; shift it once so stamps are wall-clock time.
                started = seconds(rgb)
                to_epoch = time.time() - started
            for message in imu.tryGetAll() if imu else ():
                for packet in message.packets:
                    a, g = packet.acceleroMeter, packet.gyroscope
                    recording.add_imu(seconds(a) + to_epoch, (g.x, g.y, g.z), (a.x, a.y, a.z))
            for message in video.tryGetAll() if video else ():
                recording.add_video(seconds(message) + to_epoch, message.getData().tobytes())
            if seconds(rgb) - started < warmup:  # auto-exposure is still settling
                continue

            image, depth_mm = rgb.getCvFrame(), depth.getFrame()
            if first is None:
                first = seconds(rgb)
                transform = rgb.getTransformation()
                recording.write_calibration(transform.getIntrinsicMatrix(), SIZE)
                print(f"Recording to {recording.path} "
                      f"(colour field of view {transform.getHFov():.0f} deg). "
                      f"{'Press q in the preview, or ' if preview else ''}Ctrl-C to stop.")
            last = seconds(rgb)
            worst_gap = max(worst_gap, abs(last - seconds(depth)))
            recording.add_frame(last + to_epoch, image, depth_mm)
            covered.append(np.count_nonzero(depth_mm) / depth_mm.size)

            if preview:
                image[depth_mm == 0] //= 4  # darken what has no depth
                cv2.imshow("OAK-D Lite (dark = no depth, q = stop)", image)
                if cv2.waitKey(1) == ord("q"):
                    break
            if duration and last - first >= duration:
                break
    except KeyboardInterrupt:
        pass
    return first, last, worst_gap, float(np.mean(covered)) if covered else 0.0


def main():
    parser = argparse.ArgumentParser(description="Record an OAK-D Lite for RTAB-Map.")
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path("recordings") / datetime.now().strftime("%Y%m%d-%H%M%S"),
                        help="new folder to create (default: recordings/<date>-<time>)")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--duration", type=float, help="stop after this many seconds")
    parser.add_argument("--confidence", type=int, default=55, choices=range(256), metavar="0-255",
                        help="how sure depth must be to be kept: lower fills more of the picture "
                             "but adds mistakes (default: 55)")
    parser.add_argument("--no-video", action="store_true", help="don't record the 1080p video")
    parser.add_argument("--no-preview", action="store_true", help="don't open a window")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")

    with dai.Pipeline() as pipeline:
        device = pipeline.getDefaultDevice()
        calib = device.readCalibration()
        frames, imu, video = build_pipeline(pipeline, device, calib, args.fps, args.confidence,
                                            not args.no_video)

        recording = Recording(args.output)
        info = {"device": device.getDeviceName(), "usb": device.getUsbSpeed().name, "fps": args.fps,
                "confidence": args.confidence}
        if imu:
            transform, source = imu_to_base(calib)
            info["imu_local_transform"] = transform[:3].ravel().tolist()
            info["imu_local_transform_source"] = source
        recording.write_info(**info)
        print(f"{info['device']}, USB {info['usb']}, IMU {device.getConnectedIMU() or 'none'}")

        pipeline.start()
        try:
            first, last, gap, covered = record(pipeline, frames, imu, video, recording,
                                               args.duration, warmup=1.0, preview=not args.no_preview)
        finally:
            recording.close()

    if recording.frames < 2:
        raise SystemExit("No frames were recorded.")
    fps = (recording.frames - 1) / (last - first)
    print(f"\n{recording.frames} frames in {last - first:.1f} s ({fps:.1f} fps, "
          f"rgb/depth at most {gap * 1000:.0f} ms apart)")
    if fps < 0.9 * args.fps:
        print(f"Warning: frames were dropped ({fps:.1f} of {args.fps:g} fps). "
              "Use a USB 3 cable and a fast disk, or lower --fps.")
    if not args.no_video:
        print(f"{recording.video_frames} video frames, {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}")
        if recording.video_frames < 0.9 * args.fps * (last - first) - args.fps:
            print("Warning: the video has gaps or is missing. Try a USB 3 cable or a lower --fps.")
    print(f"Depth covers {100 * covered:.0f}% of the picture.")
    if covered < 0.35:
        print("Warning: that is too little for a good model. Add light, stay 0.4 to 3 m away, "
              "or lower --confidence.")
    print(f"Next: python make_db.py {args.output}")


if __name__ == "__main__":
    main()
