# Drive review

Open the exported HTML file in a current browser. The 11 recorded drives, three-frame camera windows, 3D engine and controls live in one file. The viewer needs no server, network or hardware. It contains selected synthetic counterexamples, so it cannot estimate success rates.

The [seven-drive viewer](film/choices/README.md) restores a single state seven ways, including a missed strike. It ships with a compact simulation and can be built directly from this checkout.

[Five millimetres](film/wrist/README.md) replays a common grip with different final wrist choices. See the allowed offsets, a near miss, an extra turn and a refused pickup.

[Sightlines](film/sightlines/README.md) reconstructs a receiving fixture. Compare the simulated camera images with the physical landing, move a virtual lens and inspect a shared sensor error.

[After the warning](film/stops/README.md) compares two drives on the same clock. Change the timing of a zero request, inspect the suspension and look up every measured delay.

A separate [simulation film and offline player](film/README.md) combine stereo reconstruction, route search and a tool pickup. The two viewers share the same mechanical model.

## What to inspect

| Case | Try this | Check |
|---|---|---|
| A narrow pass | Compare at 5.070 s, then switch from the camera to the map | Same course, only 16.3 mm between body centers at the preceding full sample. The map run holds after a left rear contact. |
| Between samples | Select First contact, then press the right arrow | A rear link registers 96.9 N at 5.708 s. The 5.720 s measurement misses it. The terminal camera approves an invalid trip. |
| Delayed stop | Change between the original requests, the speed rule and the learned score | All five trajectories share the commands up to the cut. The delayed speed rule introduces a contact 1.570 s after its change. |
| Still sliding | Inspect the evidence and switch approaches | The camera accepts a drive moving at up to 32.98 mm/s in the last ten samples. The independent limit is 25 mm/s. This scene uses a spherical approximation for tire contact. |

Click the cube to see the solver primitives. Visual details, including hub extensions, tires with treads and trim, are illustrative. The post represents an optical target and has no collider. In link view the foreground tire is faded to expose the suspension. The cyan comparison wire is a positional aid using the other run's recorded body transforms. The gap readout is between body centers. It is distinct from the clearance to a post or a step.

Click **Inspect evidence** for the actual virtual camera frames, decision and trace ID. Camera checks use the [projected support calculation](../../experiments/clearance_study/README.md). The separate evaluator checks trip history and rest. A colored pin marks a qualifying contact, then leaves a smaller marker at the first location. The chart can display one 2 ms sample even when smooth playback skips that instant. The raw result and the state of the rover at the current cursor are separate.

## Rebuild the local bundle

From the repository root, with Python 3.11, NumPy 1.26.4, MuJoCo 3.3.7, pytest and a current Node.js installation (tested on 25.9), run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
python -m pytest -q tools/drive_review/test_export.py experiments/stop_replay
cd tools/drive_review
python export.py build/panel.json
python export.py build/panel.json --verify
npm ci --ignore-scripts --no-fund --no-audit
npm run check
npm run build
npm test
```

The last command opens a temporary, offline Chromium instance. Set `CHROME_PATH` if its executable is outside the detected paths. `npm run preview` renders inspection frames under `build/shots`. `npm run bench` measures input event costs and animation callback intervals. Output products stay outside Git. The build can write a different destination with `npm run build -- /path/to/review.html`. The three.js license is embedded in the output. The browser needs native gzip decompression and canvas. Without WebGL 2 it falls back to an orthographic plan. Offline tests exercise that branch explicitly.

Each [post tape](post-cases.json) includes step geometry, motor settings, compressed side demands, a rounded visual reference, terminal evidence, camera frame receipts and a joint/force trace identity. The [stop example](../../experiments/stop_replay/README.md) has its own independent input. An export recreates all drives and rejects changed solver outputs by design. For environments whose floating-point results differ, use the distributed single-file HTML or run the app build with the verified `panel.json` from the reference machine. No new result should inherit an old verdict.

To re-extract the post data under the [full experiment environment](../../experiments/post_approach/README.md), run `python tools/drive_review/capture.py "$R/post" tools/drive_review/post-cases.json --verify` from the root. This cross-checks all archived body samples, motor requests, velocities, contact peaks, loads, wheel speeds, tilt and camera receipt identities. It uses the earlier six-arm archive, separate from the later stop-margin study.

## Data and timing

The export computes each body pose with MuJoCo kinematics. The solver's scalar-first quaternions become x,y,z,w. Component centers and axes remain relative to the actual body frame. The tests reconstruct every geometry on multiple frames and check against a separate position solve. The browser interpolates translation and uses shortest-arc quaternion interpolation. Poses use six decimal places, loads three, torque four. Numerical channels hold the last complete sample. Side requests last until the next left boundary. There is no new demand at the final timestamp. The camera previews are lossless grayscale PNGs of the three synthetic exposures. No interpolation is used for force measurements. If two solves have the same timestamp we keep the largest force for plotting and retain endpoint detection separately.

An offline headless run on a shared Apple M4, Chrome 159.0.8154.113 using Metal, measured a 965 × 558 drawing area in a 1280 × 800 viewport. The run used 15 warm-ups and 100 time changes, once per animation callback. Median and p95 callback intervals were both 16.7 ms with and without comparison. The p95 synchronous input handler cost was 0.2 ms alone and 0.3 ms with comparison. Handler timing excludes asynchronous drawing. Callback cadence is distinct from end-to-end display latency, model latency and the onboard control period. Recheck after changing browser, GPU or resolution.
