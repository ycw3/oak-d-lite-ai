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

### macOS: using the downloaded app instead of Homebrew

The [releases page](https://github.com/introlab/rtabmap/releases) has prebuilt `.dmg` files, for example
[0.24.2 for Apple Silicon on macOS Tahoe](https://github.com/introlab/rtabmap/releases/download/0.24.2/RTABMap-0.24.2-Darwin-Tahoe-Apple-Silicon-cv4.dmg).
Drag `RTABMap.app` into `/Applications`. The command-line tools are inside it, in `Contents/bin`, but they
look for their libraries in Homebrew's folders, so point them at the copies in the app:

```bash
DYLD_FRAMEWORK_PATH=/Applications/RTABMap.app/Contents/Frameworks \
DYLD_LIBRARY_PATH=/Applications/RTABMap.app/Contents/Frameworks \
/Applications/RTABMap.app/Contents/bin/rtabmap-reprocess -odom --Rtabmap/DetectionRate 2 recordings/office/raw.db recordings/office/map.db
```

To run the `rtabmap-reprocess` and `rtabmap-export` commands below as written, add this to `~/.zshrc` and
open a new terminal:

```bash
for tool in rtabmap-reprocess rtabmap-export; do
  alias $tool="DYLD_FRAMEWORK_PATH=/Applications/RTABMap.app/Contents/Frameworks DYLD_LIBRARY_PATH=/Applications/RTABMap.app/Contents/Frameworks /Applications/RTABMap.app/Contents/bin/$tool"
done
```

## Use

```bash
python record.py recordings/office
```

Press `q` or Ctrl-C to stop. The preview darkens pixels that have no depth. Blank walls and screens always
are, but if most of the picture is dark, add light or try `--confidence 15` (the default is 55).

```bash
python make_db.py recordings/office
```

This also cleans the depth: it drops points that disagree with their surroundings and fills small gaps in
smooth surfaces. Add `--raw-depth` to skip that if small objects lose too much detail.

```bash
rtabmap-reprocess -odom --Rtabmap/DetectionRate 2 recordings/office/raw.db recordings/office/map.db
```

```bash
rtabmap-export --mesh --texture --high_gain 0 --max_range 3 recordings/office/map.db
```

The model is written next to `map.db` as `map_mesh.obj`. `--high_gain 0` keeps the colours close to
what was recorded; by default RTAB-Map brightens the texture until its lightest 10% is plain white.

Use `--cloud` instead for a point cloud, or open `map.db` in `rtabmap-databaseViewer` to inspect the
trajectory and loop closures.

### Scanning well

- Hold still for the first two seconds, then move slowly. Blur is the usual reason tracking gets lost.
- Stay about 0.4 to 3 m from surfaces. The stereo pair cannot see closer, and its error grows with
  the square of the distance.
- Depth comes from matching texture, so blank walls, white desks, glass and dim rooms leave holes, and
  glossy screens show the depth of their reflection. Anything with a pattern helps: a newspaper or
  patterned cloth on the desk, sticky notes on the wall, a picture on the screen.
- End where you started, facing the same way, so RTAB-Map can close the loop and remove drift.

### If the model looks broken

```bash
python check_scan.py recordings/office
```

This measures the recording and writes `check.jpg`, where the red outlines found in the depth should sit on
the edges of objects in the colour image.

- **Depth covers less than about a third of the pixels**: neighbouring triangles take their pictures from
  different photos, which looks like shattered glass. Record again with more light or a lower
  `--confidence`, 0.4 to 3 m away. To get the most out of the recording you have, add
  `--decimation 1 --texture_depth_error -1 --texture_d2c` to `rtabmap-export`.
- **Depth is more than about 6 px off the colour**, or the two halves are off in opposite directions: the
  colour and depth images don't line up, so pictures land beside the objects they belong to.
- **Neighbouring photos disagree by more than about 2 px**: the camera's path is wrong. Move more slowly.

## View it in VR with LÖVR

RTAB-Map cannot write glTF/GLB, so export a lighter textured OBJ (this replaces `map_mesh.obj`) and
convert it with `make_glb.py`:

```bash
rtabmap-export --mesh --texture --texture_size 4096 --high_gain 0 --max_range 3 recordings/office/map.db
```

```bash
python make_glb.py recordings/office/map_mesh.obj recordings/office/office.glb
```

This also levels the model by its floor and tabletops, and turns RTAB-Map's Z-up axes into the Y-up that
glTF and [LÖVR](https://lovr.org) use. Levelling matters most for the early OAK-D Lites that have no IMU
(`record.py` prints `IMU none`): their maps are tilted by however the camera was held at the start. Put
`office.glb` in your LÖVR project folder, next to this `main.lua`:

```lua
function lovr.load()
  model = lovr.graphics.newModel('office.glb')
end

function lovr.draw(pass)
  -- 1.3 = height of the camera above the floor when you started recording, in metres
  pass:draw(model, 0, 1.3, 0, 1, math.pi / 2, 0, 1, 0)
end
```

The model is life-size and its origin is where the camera started, so it has to be raised by that
height. The 90 degree turn makes the direction the camera first faced "forward" in LÖVR.

`--poisson_size` is the target triangle size in metres. Things smaller than a few triangles break up into
shards that show mismatched pieces of different photos, so lower it to 0.02 for a desk or other small
objects. RTAB-Map can only halve or double the real size, so small changes may do nothing.

If the frame rate drops, raise `--poisson_size` or lower `--texture_size`. For a simulated 5 x 4 m room
with a 4096 px texture:

| `--poisson_size` | Triangles | GLB size |
| --- | --- | --- |
| 0.03 (default) | 185k | 9.6 MB |
| 0.06 | 43k | 6.3 MB |
| 0.12 | 10k | 5.6 MB |

Don't rely on `--max_polygons`: the RTAB-Map 0.22.1 build this was tested with ignored it silently.

## Better models of plain rooms: use the colour images only

The OAK-D Lite measures depth by matching texture, so white walls, desks and screens come out badly
however it is processed. [room2glb](https://github.com/ycw3/slam-ai) predicts depth with a neural network
instead, which copes with those, and it works on the 1080p video in these recordings too:

```bash
room2glb recordings/office/video.h264 -o office.glb
```

Recordings made before `record.py` saved a video don't have one. `python make_video.py recordings/office`
makes a 640x480 `video.avi` from their images, to use instead.

The network can only guess how big the room is. The camera's stereo depth can measure that:

```bash
python check_scale.py recordings/office office.glb
```

This prints the correction to apply, for example:

```bash
room2glb recordings/office/video.h264 -o office.glb --resume --scale 0.93
```

The result is already upright, with the floor at height 0, so in LÖVR draw it with
`pass:draw(model, 0, 0, 0)`.

## Recording format

| File | Contents |
| --- | --- |
| `rgb/<stamp>.jpg` | 640x480 colour, undistorted |
| `depth/<stamp>.png` | 16-bit depth in mm, registered to the colour image, 0 = none |
| `calibration.yaml` | colour intrinsics, RTAB-Map/ROS format |
| `imu.csv` | raw gyro and accelerometer at 200 Hz, EuRoC format (absent if the camera has no IMU) |
| `video.h264` | 1920x1080 colour at 30 Mbit/s, as the camera encoded it, lens distortion included |
| `video.csv` | capture time of each video frame, one per line |
| `info.json` | device details and `imu_local_transform` (3x4, IMU to RTAB-Map's base frame) |

Stamps are capture times in seconds, shared by the images, the video and the IMU. Expect about 0.7 GB per
minute at 30 fps, of which 0.2 GB is video (`--no-video` leaves it out).

The video shows the same width as the images but less height, because 1080p is 16:9 and they are 4:3. Some
players can't open a bare `.h264` file. This wraps it in an ordinary one without changing the picture:

```bash
ffmpeg -framerate 30 -i recordings/office/video.h264 -c copy recordings/office/video.mp4
```

### Opening it in the RTAB-Map GUI

Under *Preferences > Source*, either:

- **`raw.db`**: source type *Database*, and tick *Ignore odometry saved in the database*.
- **The folder**: source type *RGB-D*, driver *Images*. Set the `rgb` and `depth` paths, depth scale
  factor 1, calibration file `calibration.yaml`, and tick *Use file names as timestamps*. To use the
  IMU, also set `imu.csv`, the 12 numbers of `imu_local_transform` separated by spaces, and an IMU
  filter.
