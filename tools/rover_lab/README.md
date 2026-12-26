# Local perception checks

These paths use prepared images and recorded data. Keep hardware disconnected. Use separate environments for the laptop wheels and the Humble workspace.

| What to check | Entry point | Evidence |
| --- | --- | --- |
| Stereo and IMU recordings | [ROS 2 bag review](sensor_bag.md) | Inspect exposure timing, import camera data and join independently logged drive readings |
| Wheel feedback, clock and drift | [Rate review](rates.md) | Compare startup direction, estimated motion and independent poses |
| Camera mount across two checks | [Setup review](camera_setup.md) | Distributed texture, horizontal plane and an independent survey |
| Motion and forecast failures | [Low progress](low_progress.md) | Compare past tracking, future motion and camera loss in a single offline pass |
| Repeated alignment | [Precision review](precision_review.md) | Trace recent and one-second image constraints, reacquisition and coverage on a synthetic five-second sequence |
| Lower camera rate | [Keyframe review](keyframe_review.md) | Compare 5 and 10 Hz, including missing frames and the return of a usable match |
| Camera-only odometry | [Rolling stereo](window_review.md) | Compare pair and five-frame geometry on another rectified rig, with explicit breaks |
| Stereo feature budget | [Paired replay](trails_review.md) | Compare sparse and full-size feature detection on exactly the same camera exposures |
| Camera recovery | [Return after loss](gap_review.md) | Check both bounding images, the delayed position offset and drift on return |
| Camera motion and slip | [Stereo](visual.md) and [floor alignment](floor_motion.md) | Displacement, explicit losses, predictive uncertainty and separate reference scores |
| Calibration, geometry and refusal | [Stationary replay](#stationary-post-replay) | One receipt for each image pair, including every miss |
| Existing recorded data | [Bag import](#import-a-recorded-ros-2-bag) and [survey scoring](survey.md) | Immutable inputs, capture stamps and held-out measurements |
| Hammer model | [Pinned ONNX replay and timings](hammer.md) | Actual model output, a selected fixture and a blank image |
| Wire types | [Interface tests](../../ros2_ws/src/rover_interfaces/README.md) | C++ types and Python serialization |
| ROS delivery | [Isolated subscriber checks](#observe-a-local-ros-2-replay) | Real middleware, artificial inputs and no field endpoints |

## Stationary post replay

Evaluate a known practice board from paired rectified camera and registered depth images. The observer reports the marker center in the left optical frame, including range disagreement and image quality checks. The optional artificial fixture exercises three-frame verification. The offline replay opens no ROS nodes or device handles and issues no commands.

## Run from the repository root

Use a clean Python 3.11 environment outside existing ROS installations. The small experiment uses one OpenCV distribution and the team's NumPy 1.x constraint. Leave the installed Jetson packages unchanged.

```sh
python3 -m venv /tmp/rover-post-env
. /tmp/rover-post-env/bin/activate
python -m pip install -r tools/rover_lab/requirements.txt
export PYTHONPATH="$PWD/ros2_ws/src/perception"
python -m unittest discover -s tools/rover_lab -p test_post_replay.py -v
run_dir="$(mktemp -d)"
python tools/rover_lab/make_post_fixture.py "$run_dir/fixture"
python tools/rover_lab/post_replay.py "$run_dir/fixture" > "$run_dir/receipts.jsonl"
python tools/rover_lab/benchmark_post.py --count 100 --seed 1701
```

Read each JSON line. A valid file can contain refused measurements. The CLI exits 0 after a complete evaluation and 2 on malformed input. The generator requires a new directory. Store recordings and outputs outside the checkout.

The 15-frame example produces `FIXTURE_MATCH` only at frame 002 and 014. It includes a different ID, no marker, missing depth, mismatched times, wrong range, missing coverage, unconfirmed rest, an out-of-band point and an obsolete calibration. Frames after a refusal start a new window. A visible point on the example board is about 0.863 m from a rectangular footprint.

## Use a real stationary recording

Make a new folder containing `run.json` and one `.npz` per observation. Start from a generated manifest and **remove the entire fixture field**. Use an independent survey for scoring after predictions are saved. Keep the raw recording and its digest separately.

| File or field | Meaning |
| --- | --- |
| `format` | `rectified-axial-metres-v1` |
| `run`, `serial`, `epoch`, `calibration`, `frame` | Unique run, device identity, positive clock epoch, calibration revision and source optical frame. Use one camera mode throughout. |
| `width`, `height`, `fx`, `fy`, `cx`, `cy` | Rectified image dimensions and **left projection** in pixels after any crop and resize. |
| `marker_id`, `edge_m` | One expected DICT_4X4_50 ID and measured black-square side excluding the white margin. The 15 cm practice value is an example. |
| `observations` | Ordered records, each with a unique `sample` and `file` basename, matching `epoch`, `frame`, `calibration` and the four fields below. |
| `image_ns`, `depth_ns`, `use_ns`, `clock_bound_ns` | Exposure stamps and decision or recorder time in a single qualified domain, plus total clock uncertainty. Raw reception time cannot replace a missing capture time. |
| Per-frame NumPy archive | `gray` is rectified uint8 H×W. `z_m` is registered float32 or float64 axial depth in metres, same pixels and shape. Invalid depth may be NaN. No pickle. |

Real recordings return only `OBSERVED` or `REFUSED`. `OBSERVED` establishes a candidate position, with no pose orientation, global coordinates, terminal goal or evidence of stopping. The input manifest supplies identity and clock claims. Verify them against independent records. Recorder time supports an acquisition check only. It excludes downstream inference and controller latency.

## Compare with a survey

Use the [independent survey scorer](survey.md) to count every positive, miss and false accept. Receipts include SHA-256 digests for the manifest and each image archive. Hashing and file I/O are outside the observer benchmark.

## Screening assumptions

* All checks are provisional. Require exactly one decoded ID. Refuse small tags below 12 px, invalid projection, corner RMS over 2 px or nonpositive depth. Require PnP and median depth to agree within both 8 cm and 2% of the measured axial depth. At least 80% of the patch must be finite and positive, with MAD at most 25 mm and p90 minus p10 at most 100 mm.
* Reject pair skew over 10 ms, combined clock uncertainty over 2 ms and source age including uncertainty at or above 200 ms. Each stamp must advance independently. A reversed decision clock blocks the rest of that run.
* In the generated fixture only, transform the point into the body frame. Take the horizontal distance to the rectangular footprint. Keep the whole assumed error interval inside the practice band. Require measured-rest and coverage witnesses younger than 100 ms, bounded motion and three still-fresh positions within 4 cm of one another. The fixture assumes a static transform and a synthetic witness at each frame.
* This point gap cannot establish actual minimum clearance to the entire post. A field decision additionally needs measured shape envelopes, uncertainty, independent state and clearance verification, contact constraints, stop evidence and separate approval.

## Performance checks

The benchmark times one full-frame call including detection, corner refinement, PnP and depth validation. Generation, transport, decoding and I/O are outside the timer. The near set spans 1.5–3 m and the far set 3–5 m. Degraded near samples have more blur and lower contrast. Negatives include incorrect IDs, scale and depth. Count refusals as failures on positives. p95 error is conditional on acceptance.

Choose a fresh seed after selecting parameters. Compare identical scenes and CPU settings, include cold and steady runs separately and record all negative proposals. Re-run with the actual camera and consumer under competing onboard load before drawing operational conclusions.

## Shadow and scale checks

The detector applies a fixed power of 0.45 to normalized image intensities with one lookup table. Corner refinement and geometric checks still use the original pixels. The absolute range check now has a fractional ceiling too. A fixed 8 cm tolerance alone allowed a 4% focal shift to pass at short range.

In a 48-setup synthetic comparison, both observers saw five positive and six negative conditions at every setup. The nuisance variables included oblique boards, a cast shadow, a simulated pitch change, stereo quantization and a hidden focal shift. The development set used different poses. All 528 images were scored, including a target that moved out of the field of view. These are artificial conditions. A real calibration error can affect depth and PnP together.

| 1280 × 720 comparison | Previous edge fit | With lighting and relative scale |
| --- | ---: | ---: |
| Within 10 cm overall, OpenCV 4.11 | 192/240 | 232/240 |
| Shadow views | 1/48 | 42/48 |
| Oblique views | 48/48 | 47/48 |
| Incorrectly accepted negatives | 16/288 | 0/288 |
| Within 10 cm overall, OpenCV 5.0 | 191/240 | 230/240 |
| Incorrectly accepted negatives, OpenCV 5.0 | 16/288 | 0/288 |

For the separate procedural benchmark, `--seed 974441 --count 400` yielded 1,187/1,200 positives within 10 cm for both versions on OpenCV 4.11. Four cases improved and four regressed. Neither version accepted any of 1,600 negatives. A failed decode and a geometry refusal are both unusable. Keep the rejection reasons separate when porting to a different camera or library.

## Why the observer fits edges

The initial observer used the default threshold sweep and subpixel corners. The new observer uses one 13 px threshold window over the full practice image, samples twelve profiles per edge, fits lines to the dark transitions and intersects adjacent edges. Weak profiles or a correction of two pixels or more fall back to subpixel corners. Both arms of this first comparison used an 8 cm depth-consistency limit. The legacy OpenCV API uses its default detector settings.

A paired test used seed 310733 and 400 positives per family. Each of eight negative groups had 200 trials. Both observers saw the same generated frames in random order, after eight warm-ups each. This run used Python 3.11, OpenCV 4.11 and NumPy 1.26 on an ARM Mac. The requested OpenCV thread count was 1. The backend reported 10.

| Result | Initial observer | Edge fit |
| --- | ---: | ---: |
| Within 10 cm at 1.5–3 m | 400/400 | 400/400 |
| Within 10 cm at 3–5 m | 343/400 | 396/400 |
| Within 10 cm on degraded near views | 394/400 | 398/400 |
| Incorrectly accepted negatives | 1/1,600 | 0/1,600 |
| p95 PnP Z error, same 1,136 accepted positives | 62.8 mm | 15.5 mm |
| p95 final 3D error, same accepted positives | 3.55 mm | 3.22 mm |
| Observer p50 / p95 / p99 | 5.07 / 6.77 / 8.16 ms | 1.79 / 2.68 / 3.44 ms |

There were 58 recovered positives and one new miss (far case 313319). Among all accepted positives, p95 3D error went from 3.57 mm to 3.67 mm as more difficult cases were admitted. The simulated depth is close to ideal. Rerun the same scenes with `--seed 310733 --count 400`. These examples are now regressions. Use independent setups for subsequent promotion decisions, especially under exposure changes, different print scales, multiple visible IDs, lens changes, motion blur and missing depth.

## Import a recorded ROS 2 bag

This path reads an existing, trusted local bag in place using the [rosbags reader](https://ternaris.gitlab.io/rosbags/topics/rosbag2.html). It creates no ROS publishers or subscribers. Start with a short, stationary board recording. Install this branch's requirements before running the tests.

Copy `profile.example.json` outside the repo. The blank defaults deliberately cannot pass. Use a unique run ID, camera serial, positive clock epoch, calibration revision, actual optical frame, measured black edge in metres and expected marker ID. Fill the three exact topic names from recording metadata. Confirm that rectified left image, projection and registered depth share the same frame and that the recorder and image timestamps are mapped into the same domain. Supply the **measured total** clock uncertainty in nanoseconds. Leave the profile unqualified if the mapping cannot be verified.

* Use `axial_m` for confirmed 32FC1 metres or `axial_mm` for confirmed 16UC1 millimetres. Euclidean ray distance is unsupported. The source image may be mono8, rgb8, bgr8, rgba8 or bgra8.
* The importer checks [Image row stride and endian order](https://github.com/ros2/common_interfaces/blob/humble/sensor_msgs/msg/Image.msg) and uses the [rectified left projection P](https://github.com/ros2/common_interfaces/blob/humble/sensor_msgs/msg/CameraInfo.msg). It refuses changed encoding, right-camera projection, uncalibrated input, binning and ROI overrides.
* Match the image and CameraInfo stamp exactly. Match the first available ordered depth sample within 10 ms. Each source stamp must advance, with at most six buffered messages per topic. The importer aborts on clock reset, mode change or mixed frames. It never reuses a depth sample. This deliberately narrow contract can reject otherwise usable recordings.
* The latest recorder receipt among a triple becomes `use_ns`. This measures transport to the recorder only. If the recorder used simulated time or a different clock, establish the mapping independently before extraction.

```sh
python tools/rover_lab/extract_post_bag.py "$BAG_DIR" --profile "$PROFILE" --out "$NEW_FOLDER" --limit 120
python tools/rover_lab/post_replay.py "$NEW_FOLDER"
```

Set BAG_DIR to the existing ROS 2 bag, PROFILE to the filled JSON and NEW_FOLDER to a fresh path outside the bag and checkout. The default 120-pair cap bounds disk usage for short clips. At 1280 × 720 allow about 553 MB for 120 uncompressed gray and float-depth pairs. Review `extraction.json` for unmatched messages and queue overflow. A limit flag means that counts refer to the consumed prefix and final queues may be incomplete. The importer commits the output folder only after a complete valid extraction. Keep all data private. No recording can produce a fixture match through this path.

## Observe a local ROS 2 replay

Use a separate Humble workspace without device mounts or a field network. The only new publisher is a typed observation under the test namespace. No service or action runs. Build `rover_interfaces` before `perception` using the dependencies in each package manifest. This path uses the environment's own OpenCV and NumPy. Do not pip-install the laptop wheels over ROS bindings.

```sh
cd ros2_ws
colcon build --packages-up-to perception
. install/setup.sh
cd ..
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=72
python3 -m pytest -q ros2_ws/src/perception/test/test_yolo_publication.py
python3 tools/rover_lab/check_yolo_delivery.py
python3 tools/rover_lab/check_post_delivery.py --count 300
python3 tools/rover_lab/check_hammer_delivery.py --count 200
```

The callback suite and the first loopback check use controlled detector outputs and include a deliberate exception. The final loopback check runs the reviewed ONNX file. Check them separately. All three delivery scripts require a hardware-free network environment. A localhost setting alone cannot isolate other local nodes.

The post check creates synthetic camera, registered depth and CameraInfo publishers on localhost. It measures one prepared 1280 × 720 group at a time, from stamping and publication through receipt of a typed result. It deliberately sends an expired group, a wrong ID and finally a repeated timestamp. The last one must hold the run, which produces an expected error log. Eight positive warm-ups are excluded from the timing sample.

For a separate subscriber-only session on isolated inputs, run

```sh
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=72 ros2 run perception stationary_post_observer \
  --ros-args -r __ns:=/isolated_post \
  -p profile_path:="$PWD/tools/rover_lab/post_replay_profile.json"
```

The supplied profile names **synthetic** inputs only. To qualify a different recording, explicitly supply a new run, epoch, frame, calibration, device, topic map, approved role and measured marker edge. The profile camera must match rectified CameraInfo. Use a common clock including replay time, a validated depth range and a conservative calibrated isotropic position standard deviation covering that range. The example 20 mm sigma is artificial. If systematic errors or anisotropy matter, replace that model and verify coverage independently.

The pairer keeps at most six received samples per input. Duplicate stamps, epoch resets, frame mismatch and mode changes require restarting with a new identity. Reject future or expired measurements at use. If a topic stops, there is no new result. The consumer must expire the old observation. The header is image capture time. TTL is shortened when depth is older than the image, and the consumer must also subtract clock uncertainty. The optical point is never an arrival claim. Ignore rotation and the generic detector score for this position-only geometry check. INVALID has no usable location.

The observer handles only one marker in a calibrated station. A multi-marker scene, unknown 3D transforms, unbounded timing, motion, calibration drift and real obstacle clearance require separate validation.

## Paced CPU fixture

From the repository root, include `ros2_ws/src/rover_replay`, `ros2_ws/src/perception` and `experiments` on `PYTHONPATH`. Add the built extension from `tools/terrain_native` to exercise native A*. The optional grip worker needs the two frozen CPU bundles from `experiments/grip_depth`. Use a fresh local directory for each run.

```sh
python tools/rover_lab/load_replay.py --seconds 30 --mode process --wait staged --output trial
python tools/rover_lab/check_load.py trial --ring --require-clean

python tools/rover_lab/load_replay.py --seconds 3600 --mode process --wait staged \
  --backend native --models "$out/edge" --guard "$out/surface-net" --output sustained
python tools/rover_lab/check_load.py sustained --ring --output sustained-check.json
```

The test paces independent lease, camera, recorder and terrain jobs at 50, 20, 10 and 5 Hz. With weights, a fifth job exercises grip scoring at 4 Hz. Each worker processes generated inputs. The lease test repeats a virtual grant, command, coverage decision and expiry. It cannot measure physical stopping time. Camera and recording jobs use a bank of 16 observations. The recorder cycles through 16 fixed pages with JPEG previews and millimetre depth PNGs. It does not implement a flight recorder.

`--mode thread` shares a process. `--mode process` isolates the interpreters. `--wait direct` waits to the scheduled start. The staged mode allows several shorter waits near the deadline without priority changes or busy spinning. The control variant uses tighter waits on the lease worker only. Jobs skip superseded slots. Raw NPY columns hold slot index, actual start and end in monotonic nanoseconds from the job's origin and job-specific result. The last column counts eligible observations or successful lease checks, recorded bytes or expanded cells. Result differences on variable inputs need separate interpretation.

Report dispatch delay, work and response time separately. A late completion still counts as a completed job. A skipped slot is an independent missing result. The checker recomputes counts and quantiles from all traces, lists exceptions and can decode the retained preview ring. CPU time divided by wall duration is an approximate core equivalent. Peak RSS uses process high-water marks. Do not sum thread RSS. This test omits physical sensor I/O, the DDS graph, GPU load, power, clock scaling, thermal measurements and the rover enclosure.

To compare periodic phasing, repeat with `--wait paced --schedule spread`. The default aligned schedule releases the first job of each stream at the same instant. Spread offsets the first releases by 0, 3, 7, 17 and 5 ms for lease, camera, recording, planning and grip respectively. Each offset stays below one period, preserving the total number of releases. The paced wait uses repeated short sleeps without busy polling. It may consume more CPU. Keep the worker script unchanged until the run has ended.

`python tools/rover_lab/overruns.py sustained` groups events by timing evidence. The per-job `release_ms` is relative to its first release. Add `phase_ms` to get `common_release_ms`. Gaps between jobs can include time spent waiting, housekeeping, and time the process was not scheduled. Their cause cannot be inferred from the two timestamps alone. Keep all skipped slots in the denominator even when p99 looks good.

## Rehearse the offline stations

Use the same Python environment and two model directories as `experiments/grip_depth`. Add `experiments`, `ros2_ws/src/perception`, `ros2_ws/src/rover_replay` and optionally the native terrain build to `PYTHONPATH`. Each recording needs an empty destination that does not exist yet.

```sh
python tools/rover_lab/rehearse.py record rehearsal --models "$out" --seed 71420
python tools/rover_lab/rehearse.py verify rehearsal
python tools/rover_lab/rehearse.py verify rehearsal --models "$out" --repeat
python tools/rover_lab/rehearse.py record drill --models "$out" --seed 71423 --script faults
```

A record includes seven capability reviews, nine independent assisted control traces, a cancellation preflight and two generated trace-reader checks. The load CSV is an artificial input for the reader. It does not time the host. The approach and delivery share one loaded navigation run. The other fixtures reset separately. The recording includes the initial scenario, sources, evidence and checksums. The top-level receipt is written last. The nominal script expects completion at every station. The fault script expects all seven to withhold completion. Both also require the assisted and bookkeeping checks. An unexpected outcome leaves the receipt for review and exits nonzero.

`verify` checks the file inventory, replayable load and navigation logs, station bindings, witnesses and verdicts. `--repeat` also regenerates every observation, model output and physics result in a new directory and requires an identical receipt. Use the same numerical dependencies and backend for this strict comparison. An evidence digest identifies bytes, not their authenticity or independent review. The rehearsal contains no authorization, physical operator, site experiments, real timing gates, video, or field results. It cannot establish readiness for a real trial.

### Compare seating and descent separately

```sh
python tools/rover_lab/compare_seating.py height.json --seed 113520 --count 100 --experiment height
python tools/rover_lab/compare_seating.py descent.json --seed 161302 --count 100 --experiment descent
```

The `fixed` and `observed` labels denote the reference and candidate in each pair. For `height` both descend directly and only the candidate compensates drift. For `descent` both compensate and only the candidate brakes before final approach. For `both` the original fixed-height direct motion is compared to both changes together. Every pair checks the same route and retained-load history. The descent comparison also requires equal placement heights.

Report completion, holds and peak force distributions over all descents. The time and per-pair peak changes are for joint completions, with that denominator recorded separately. Forces are sums over simulated deck contacts. These experiments have no calibrated physical load rating. The timing change is the extra duration of the simulated motion, independent of host execution time.

### Test difficult post views in closed loop

```sh
python tools/rover_lab/compare_routes.py routes.json --seed 621410 --count 400 --fault-seeds 8 --workers 3
```

The reference uses the original native threshold search. The candidate rescans selected failed frames. A process-local test wrapper switches this option for the comparison and measures observer calls. The environment seed, fault and simulated sensor behavior stay fixed for each pair. The reported interval resamples complete nominal pairs. Frame timings include contention and run outside the virtual clock, so also check deadlines on the intended computer with real recordings.

### Check low-light failures at matching exposure

```sh
python tools/rover_lab/contrast_trials.py low-light.json --seed 812310 --scenes 500 --workers 2
```

Every setup has two valid targets and eight controls across separate renders. The latter include a same-ID pair with one side bright and one dim, conflicting IDs, incorrect panel scale, missing targets and axial errors of both signs. Compare the observer with and without the border and secondary-location tests. Any accepted control or axis error over 10 cm counts as wrong. The degraded positive adds blur, a smooth illumination gradient, noisy depth and random missing samples. Keep both numerator and denominator. Accuracy on accepted views alone misses the cost of holds. These are synthetic inputs from a shared ideal camera model.

### Translate host timing into a stop hypothesis

```sh
python tools/rover_lab/writer_budget.py trial --output writer.json
```

The measured workload checks independent grants. This additional analysis asks a different question. If the same dispatches formed a continuous stream for a single already authorized task, could they keep a device updated? Treat the observed start as issue and completion plus an assumed 0, 2, 5 or 10 ms of ordered delay as arrival. Assume every other prerequisite remains valid to isolate host timing. Start with a fresh virtual grant. A successful update must arrive before both its own expiry and the previous writer deadline. The model cannot reset that deadline with a late sample.

Report the elapsed time from each start to the **next** arrival in nanoseconds and also compare integer milliseconds on the same local clock. The latter can expire up to one millisecond sooner. The checker compares the first analytical rejection with `VirtualSink`, then challenges the latch with another sample. The remaining gap count describes timing opportunities only. The model never re-arms. The first and last partial periods are reported separately. An ongoing stream would still need fresh permission, sensor coverage, a qualified time mapping and an independent physical inhibit. Changing the timeout to fit the host trace would change the stopping assumptions.

### Compare periodic writers simultaneously

```sh
python tools/rover_lab/paired_timing.py matched --seconds 3600 --models MODELS/edge-center --guard MODELS/surface-net --backend native
python tools/rover_lab/paired_timing.py matched --verify --ring
```

Three isolated model workers share one local monotonic start time with four background processes. Two use 20 ms releases with different wait strategies. A third uses the staged wait and a 10 ms period. All run the same synthetic lease and plant operation. The physical controller frequency is unchanged. The all-process comparison adds the cost of the extra workers and their shared wakeups. It estimates relative timing under that contention. It cannot predict a new host in isolation.

Check missed periods at each worker's own deadline separately from modeled 40 ms expiry. The comparison groups the latter by nonoverlapping ten-second windows at the next arrival, including the final partial window. A shared event window does not prove a common cause. See the per-arm traces and source checksums in the folder. `--ring` requires the retained circular preview. Omit the flag for a trace-only copy.

### Compare surveyed and updated routes

```sh
python tools/rover_lab/map_routes.py detours.json --seed 492217 --count 25 --fault-seeds 3 --workers 3
```

For each independent scene, pair the original prior with the measured overlay in seven layouts, then run a separate fault matrix on the ridge route with mapping. The four detour layouts test the controller's response to unsurveyed obstacles. Success is never required on an impassable layout. A green decision at the wall or occupied endpoint counts as a failure. Resample complete scenes for the paired change, retaining the dependence among layouts. Review individual holds, missed fault triggers and prohibited events separately.

The `--detour-weight` setting adds a soft clearance cost only to replacements. Compare against weight zero using identical seeds. Keep impassable cases in both sweeps. Compare distance and time only on paired completions, and list losses and gains on the full set. A shorter stopped route does not represent a faster delivery.

## Sample a corrected marker grid

```sh
python tools/rover_lab/marker_samples.py contrast results/contrast.json --cells 8 --seed 865210 --scenes 500
python tools/rover_lab/marker_samples.py routes results/routes.json --cells 8 --seed 821040 --scenes 100 --faults 5 --workers 3
```

This test changes only the number of rectified samples per cell in the OpenCV ArUco decoder. See [bit extraction](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html). Eight per side increases sampling during perspective correction. It cannot restore missing optical detail. Every decode inside a given arm of the comparison uses the chosen setting. No fallback discards a wrong ID after seeing it. The original edge, plane, depth, role and temporal checks are shared.

The four-sample and candidate observers see the same synthetic post configuration. The low-light study regenerates each image deterministically. The route test propagates each result through the simulated vehicle so later images may diverge. It uses five layouts per seed and resamples entire scenes for the paired interval. Inspect lost approaches and unexpected control accepts as well as gains. The local patch is scoped to a single test process and restored afterward. Keep the runtime setting fixed until a versioned profile, field set and timing data support a change.
