# oak-d-lite-ai

Record an OAK-D Lite with [DepthAI](https://github.com/luxonis/depthai-core), then build a map and a
textured 3D model from it with [RTAB-Map](https://github.com/introlab/rtabmap).

```
record.py ──> recordings/<name>/ ──> make_db.py ──> raw.db ──> rtabmap-reprocess ──> map.db ──> rtabmap-export ──> mesh
```

## Setup

```bash
pip install -r requirements.txt
```

On Linux, allow access to the camera once, then replug it:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Install RTAB-Map 0.20 or newer ([instructions](https://github.com/introlab/rtabmap/wiki/Installation)).
With ROS 2 it is `sudo apt install ros-$ROS_DISTRO-rtabmap`.

## Use

```bash
python record.py recordings/office
```

Press `q` or Ctrl-C to stop. The preview darkens pixels that have no depth.

```bash
python make_db.py recordings/office
```

```bash
rtabmap-reprocess -odom --Rtabmap/DetectionRate 2 recordings/office/raw.db recordings/office/map.db
```

```bash
rtabmap-export --mesh --texture --max_range 3 recordings/office/map.db
```

The model is written next to `map.db` as `map_mesh.obj`. Use `--cloud` instead for a point cloud, or
open `map.db` in `rtabmap-databaseViewer` to inspect the trajectory and loop closures.

### Scanning well

- Hold still for the first two seconds, then move slowly. Blur is the usual reason tracking gets lost.
- Stay about 0.4 to 3 m from surfaces. The stereo pair cannot see closer, and its error grows with
  the square of the distance.
- Depth comes from matching texture, so blank walls, glass and dim rooms leave holes.
- End where you started, facing the same way, so RTAB-Map can close the loop and remove drift.

## Recording format

| File | Contents |
| --- | --- |
| `rgb/<stamp>.jpg` | 640x480 colour, undistorted |
| `depth/<stamp>.png` | 16-bit depth in mm, registered to the colour image, 0 = none |
| `calibration.yaml` | colour intrinsics, RTAB-Map/ROS format |
| `imu.csv` | raw gyro and accelerometer at 200 Hz, EuRoC format (absent if the camera has no IMU) |
| `info.json` | device details and `imu_local_transform` (3x4, IMU to RTAB-Map's base frame) |

Stamps are capture times in seconds, shared by the images and the IMU. Expect about 0.5 GB per minute
at 30 fps.

### Opening it in the RTAB-Map GUI

Under *Preferences > Source*, either:

- **`raw.db`**: source type *Database*, and tick *Ignore odometry saved in the database*.
- **The folder**: source type *RGB-D*, driver *Images*. Set the `rgb` and `depth` paths, depth scale
  factor 1, calibration file `calibration.yaml`, and tick *Use file names as timestamps*. To use the
  IMU, also set `imu.csv`, the 12 numbers of `imu_local_transform` separated by spaces, and an IMU
  filter.
