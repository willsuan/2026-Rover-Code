# Bring a ROS 2 stereo recording into the review tools

[Reader](read_sensor_bag.py) · [Rate contract](rates.md) · [Motion review](visual.md) · [Camera survey](camera_setup.md) · [Stationary depth and post import](README.md#import-a-recorded-ros-2-bag)

Start with an unmodified copy of one short recording. There are two useful stopping points. **Camera only** extracts rectified grayscale pairs and reports left/right skew, missing calibrations and receipt age. **Motion** joins those images and an IMU to a separately acquired [drive trace](rates.md). Neither plays the bag or uses a robot connection.

The existing [drive subscription](../../ros2_ws/src/drive/src/drive_controller.cpp) accepts a Twist. It does not establish the signed left and right requests issued during each 20 ms interval, an independent turn measurement, a common clock or encoder feedback. Do not manufacture a rate file by repeating the last Twist or interpreting duty as speed. Without rate evidence use camera only. A recording with only a left image and registered depth belongs in the stationary post importer.

## Repeat a complete example

Use Python 3.11 and [the offline dependencies](requirements.txt). Only the generator also needs MuJoCo 3.3.7. The tests use pytest. Keep the output separate from the source recording and outside the checkout. From the repository root run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d="$(mktemp -d)/trial"
lab=tools/rover_lab
python "$lab/make_sensor_bag.py" "$d"
python "$lab/read_sensor_bag.py" topics "$d/bag"
python "$lab/read_sensor_bag.py" audit "$d/bag" "$d/rig.json" "$d/camera-check.json"
python "$lab/read_sensor_bag.py" extract "$d/bag" "$d/rig.json" "$d/camera"
python "$lab/read_sensor_bag.py" audit "$d/bag" "$d/rig.json" "$d/check.json" --rates "$d/rates.json"
python "$lab/read_sensor_bag.py" extract "$d/bag" "$d/rig.json" "$d/join" --rates "$d/rates.json"
python "$lab/visual_review.py" "$d/join" "$d/observed.json"
python "$lab/visual_review.py" "$d/join" "$d/observed.json" --reference "$d/reference.json" --score "$d/measured.json"
python -m pytest -q "$lab/test_sensor_bag.py"
```

The camera-only output is `camera/frames/run.json` and the associated unmodified grayscale pairs. Pass the `frames` folder to [stereo replay](stereo_replay.py). The joined output adds the original `rates.json` and a `body.json` document with measurements, uncertainty and the exposure map. Use `join` as the input to [motion](visual.md), [camera setup](camera_setup.md) and, for a supported profile, [forecast review](forecast.md). Keep independent reference poses outside these folders. Never feed a surveyed outcome into an estimator.

Append `--verify` to repeat the audit, extraction, review or score. Select a new destination for changed data or settings. Each extraction reopens the selected channels, checks their contents again, validates the consumer-facing files and then publishes the directory. The source digest covers the ordered topic roles, capture and receipt times and serialized payloads of all **selected** messages. It excludes other topics. The profile digest covers the normalized configuration. Preserve the underlying bag, configuration, raw reference and calibration evidence independently. Matching bytes alone cannot establish their physical provenance.

## Configure an acquisition

Use the generated `rig.json` for the shape of the input. The simulated values are only for the example. Build a new file from the survey and actual recorder. No device-specific topic names, extrinsics, safety clearances or clock offsets are assumed.

| Area | Required evidence |
|---|---|
| Identity | `format` equals `ros2-stereo-input-1`. Use `origin` of `recorded` or `synthetic`, a unique `run`, positive `epoch`, camera `serial` and `calibration`. The origin, run and epoch must agree with the optional rate file. |
| Topics | Select four distinct absolute topic paths under `topics`. Use `left` and `right` for sensor_msgs/Image, `left_info` and `right_info` for sensor_msgs/CameraInfo. Both images must be rectified. Set `rectified` to true only after checking. Supply the actual `left_frame` and `right_frame`. Frame and sensor IDs use the [short identifier](../../ros2_ws/src/rover_replay/rover_replay/records.py) format. |
| Projection | Use unbinned, uncropped CameraInfo with a positive focal length, common vertical center, square pixels and a horizontal baseline. The left translation is zero. The right projection determines baseline as −P[0,3] / P[0,0] in metres. Horizontal offset is right minus left center. The raw K matrix does not replace P. Select `span` for the disparity search. Check the measured scale and rectification against an independent object. |
| Clocks | `recorder_offset_ns` translates the bag receipt timestamps to the local epoch by integer addition. `camera_clock` and optional `imu.clock` each have `mapping`, `offset_ns` and `bound_ns`. Add the offset to a capture header in nanoseconds. The bound must cover the residual including drift and timestamp semantics over the entire short segment. For stereo it must cover the pairwise uncertainty as well as the error against the common clock. Check that headers actually represent measurement times and that the bag timestamps represent receipt. |
| Inertial data | For a motion review add `topics.imu` for sensor_msgs/Imu and the `imu` section. Omit both for stereo-only hardware. Supply `source`, `frame`, `calibration`, `health_evidence` and `rest_evidence` IDs. The last two identify externally checked sensor status and an independent witness that the first 101 samples were stationary. A covariance field alone cannot prove either condition. |
| Frames | In `imu` use `axes` of `forward-left-up`, `units` of `m-radps-mps2` and `specific_force` true. `body_from_imu` is a proper 3×3 rotation. `body_from_optical` maps rectified left optical coordinates into the body with a 4×4 rigid transform. `usable_rows` is the exclusive end of a feature area starting at row zero. Use measured angular velocity and acceleration that retains the effect of gravity at rest. The reader uses the initial specific force to estimate up. It ignores reported orientation. |

Use the topic listing to inspect connection metadata before deciding which channels to decode. Only the specified CDR channels are deserialized. The reader accepts mono8, RGB8, BGR8, RGBA8 and BGRA8 in their standard lower-case encoding names. It respects row stride. Color inputs use the same grayscale conversion as the post detector. No rescaling or image repair occurs.

## Diagnose a failed comparison

Inspect `audit` first. The command returns 2 for a refused join and retains the diagnostic file if it could parse and validate the streams. A malformed profile, changing calibration, repeated timestamp, bad clock order, unsupported interface or corrupt measurement stops the import before this step. A missing camera pair may be retained as a null slot. A missing required gyro reading or an entire absence of aligned images precludes joined extraction.

* Each side needs a CameraInfo at its exact image stamp. The two images must be unique partners within 2 ms including the stated bound. Availability uses the last receipt of all four messages. `pairing.left_rejections` counts each rejected left opportunity once. `unused` counts all unused messages by channel.
* Each IMU reading must be the unique match to its 20 ms rate tick. The reader charges its entire timestamp difference and mapping bound to integer milliseconds, rounded up. The sum of the rate and IMU errors must fit within 2 ms. It checks the unrounded receipt for early arrival and rounds receipt up when checking expiry. A clock offset is never fitted by optimizing the resulting path.
* Motion review allows one pair every 100 ms beginning at launch. Both exposure times must meet the same 2 ms limit after combining camera error with the larger of the gyro and rate errors. The pair must be ready before the next interval. `motion.optical_intervals` counts adjacent available pairs. Optical estimation may still fail on those pairs.
* A speed or time break cannot be repaired by inventing observations. Check the original sensor modes and clock synchronization. Re-establish independent evidence and use a separate run for any change. One constant offset per clock is supported. A device reset or excessive drift requires separate validated mappings.
* The initial stationary mean specific force must fall between 8.8 and 10.8 m/s², with every residual at most 1 m/s². These are diagnostic screen settings for this reader. They are neither a field calibration nor a measure of mechanical rest.

Use trusted local data. This tool reads up to 2,400 messages per camera channel and 20,000 IMU messages. It limits the exported grayscale image data to 1 GiB. A long recording must be separated by acquisition before review. The joined model uses up to 100 motion blocks with either no wheel measurements or all six. Camera-only inspection has no drive clock requirement.

## Measured conversion checks

Two CDR recordings in SQLite reproduced the simulated histories below. The fixtures use three clock origins, a rotated IMU, padded rows and the right image arriving first. The inertial example simulates angular velocity and supplies a constant rest reference, so it cannot validate an acceleration-based motion estimator. All delivered left and right grayscale arrays, the 351 aligned gyro samples, the original drive file and all five observer outputs in every block agreed with the corresponding direct inputs. The frame manifests intentionally differ because they retain their actual timing.

| Drive 357 | Selected pairs | Adjacent optical intervals | Missing estimates | Corrected endpoint error |
|---|---:|---:|---:|---:|
| Clean, no wheel readings | 51 / 51 | 50 | 0 | 15.0 mm |
| Gap, six wheel readings | 43 / 51 | 41 | 9 | 21.1 mm |

The no-encoder example also reproduced all [forecast](forecast.md) errors, including the 1.0025 m mean two-second error for the recurrent model. The six-encoder example was explicitly refused by that forecast model. A close observed position can coexist with poor predictions. A passing import does not authorize a robot or establish transfer to a physical rig.
