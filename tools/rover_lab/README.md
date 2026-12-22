# Stationary post replay

Evaluate a known practice board from paired rectified camera and registered depth images. The observer reports the marker center in the left optical frame, including range disagreement and image quality checks. The optional artificial fixture exercises three-frame verification. There are no publishers, device handles or motion commands.

## Run from the repository root

Use a clean Python 3.11 environment outside existing ROS installations. The small experiment uses one OpenCV distribution and the team's NumPy 1.x constraint. Leave the installed Jetson packages unchanged.

```sh
python3 -m venv /tmp/rover-post-env
. /tmp/rover-post-env/bin/activate
python -m pip install -r tools/rover_lab/requirements.txt
export PYTHONPATH="$PWD/ros2_ws/src/perception"
python -m unittest discover -s tools/rover_lab -v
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

## Screening assumptions

* All checks are provisional. Require exactly one decoded ID. Refuse small tags below 12 px, invalid projection, corner RMS over 2 px or nonpositive depth. Cross-check axial patch median with PnP within 8 cm. At least 80% of the patch must be finite and positive, with MAD at most 25 mm and p90 minus p10 at most 100 mm.
* Reject pair skew over 10 ms, combined clock uncertainty over 2 ms and source age including uncertainty at or above 200 ms. Each stamp must advance independently. A reversed decision clock blocks the rest of that run.
* In the generated fixture only, transform the point into the body frame. Take the horizontal distance to the rectangular footprint. Keep the whole assumed error interval inside the practice band. Require measured-rest and coverage witnesses younger than 100 ms, bounded motion and three still-fresh positions within 4 cm of one another. The fixture assumes a static transform and a synthetic witness at each frame.
* This point gap cannot establish actual minimum clearance to the entire post. A field decision additionally needs measured shape envelopes, uncertainty, independent state and clearance verification, contact constraints, stop evidence and separate approval.

## Performance checks

The benchmark times one full-frame call including detection, corner refinement, PnP and depth validation. Generation, transport, decoding and I/O are outside the timer. The near set spans 1.5–3 m and the far set 3–5 m. Degraded near samples have more blur and lower contrast. Negatives include incorrect IDs, scale and depth. Count refusals as failures on positives. p95 error is conditional on acceptance.

Choose a fresh seed after selecting parameters. Compare identical scenes and CPU settings, include cold and steady runs separately and record all negative proposals. Re-run with the actual camera and consumer under competing onboard load before drawing operational conclusions.
