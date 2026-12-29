#!/usr/bin/env python3
"""Turn the colour images of a recording into a video, for tools that work from one camera.

Only needed for recordings without a video.h264, which is sharper: made with an older record.py, or
with --no-video.

    python make_video.py recordings/office
"""
import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description="Turn a recording's colour images into a video.")
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", nargs="?", type=Path, help="default: <recording>/video.avi")
    args = parser.parse_args()
    if (args.recording / "video.h264").exists():
        parser.error(f"this recording already has a sharper video: {args.recording / 'video.h264'}")
    output = args.output or args.recording / "video.avi"
    if output.suffix.lower() != ".avi":
        parser.error("the output must end in .avi")
    if output.exists():
        parser.error(f"{output} already exists, delete it first")
    images = sorted((args.recording / "rgb").glob("*.jpg"), key=lambda p: float(p.stem))
    if len(images) < 2:
        parser.error(f"fewer than two images in {args.recording / 'rgb'}")

    fps = (len(images) - 1) / (float(images[-1].stem) - float(images[0].stem))
    height, width = cv2.imread(str(images[0])).shape[:2]
    # Motion JPEG: big files, but every frame keeps its detail, and OpenCV can write it anywhere.
    # Its built-in writer is named because others ignore the quality setting.
    video = cv2.VideoWriter(str(output), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps,
                            (width, height))
    if not video.isOpened():
        raise SystemExit(f"OpenCV could not write {output}")
    video.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    for path in images:
        video.write(cv2.imread(str(path)))
    video.release()
    print(f"Wrote {output} ({len(images)} frames, {fps:.1f} fps, {output.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
