# Check a stationary arm request against the measured yaw

The receiving reviewer can accept the wrong position if surveyed marks move together and the measured arm angle carries a matching error. The [registered experiment](PROTOCOL.md) adds an independent veto from held servo requests. It also tests a real displacement of the simulated cameras, with unchanged reported transforms and the same ideal marker projections. [Held results](RESULTS.md)

No part of this experiment controls an actuator. The request never enters the optical estimator or its arm model. A matching log does not prove the arm reached its requested position. A faulty log can withhold a good measurement.

## Reproduce the study

Use CPython 3.11 from the repository root.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m pytest -q experiments/servo_witness
python -m servo_witness.example "$r/quick" --index 143
python -m servo_witness.example "$r/quick" --index 143 --verify
```

The quick replay needs one matched scene. It reconstructs four sets of images and recomputes every diagnostic from the measured packets. The episode includes the trajectory and the hidden pose for evaluation. Each record in `quick/example.json` links a telemetry variant in `controls` to one `exposure` and its synthetic capture. The observer receives only the measured data, the separately specified goal and the checked survey. The quick replay uses one selected example from the held trial. It is unsuitable for estimating performance.

To verify the misleading observation independently, use the exact goal stored in that example.

```sh
clip="$r/quick/servo-matched-143-coupled"
python -m servo_witness.reader "$clip" "$clip/review.json" --marker-mm 0.5019915951274547 -1.9373919821134618 --verify
```

Run the full paired comparison to reproduce the estimates and timing.

```sh
python -m servo_witness.trial "$r" matched appearance negative
python -m servo_witness.score "$r" "$r/report.json"
python -m servo_witness.demo "$r" "$r/demo"
python -m servo_witness.bench "$r/demo" "$r/timing.json"
```

For a software pilot use `--pilot` on the trial, score and demo commands in a new directory. For fewer repeats of the timing loop use `--quick`. The timing script expects the four default demonstration conditions. Keep the simulator in a dedicated process because the controller measurement hook is temporarily installed around the existing physical transfer. The pilot test checks that capturing requests preserves the original transfer and witness.

## Read a measurement

The demo index names a physical release and the linked record for each intervention. The paired controller request and independent yaw records are in `tracking.json`. Grayscale images and depth use the same [receiving contract](../witness_layout/README.md) and [surveyed layout](../witness_layout/layout.json) as the preceding comparison. The new file binds the run, epoch, capture digest, exact auxiliary images, original separate arm survey and ordered joint records. The JSON results of the [reader](reader.py) always use `approval=false` and require synthetic inputs.

* The final controller request is observed before stepping. Its setter remains frozen during the receiving burst. The record names the bounded interval of this hold. The common-offset and command-only interventions alter only the logged copy.
* Each packet uses acquisition time `ms`, transport time `arrival_ms`, a sequence number matching one of the five exposures, epoch, error, status and the measured `q_rad`. A failed packet carries no angle. Every reviewer requires an aligned, healthy final packet and rejects measurements outside joint limits. Earlier feedback cannot silently replace the last sample. A packet can vote only if its acquisition interval lies within the confirmed held request. Eligible acquisition intervals must be strictly ordered and disjoint, even when the sequence IDs are distinct.
* The history diagnostic checks up to five distinct aligned packets available by the last packet’s arrival. It first checks the current 3.5 mm discrepancy limit. Three observed discrepancies within 1.5 mm are then required. The time limit is 80 ms of simulated arrival delay after the final image. It excludes processing latency. Immediate history waits zero milliseconds.
* The request is useful only as a separate source. Equal shifts in the reported request and the measured yaw cancel in this residual. An independently measured baseline remains in each result to expose the resulting failure. There is no claim that a team's servo architecture supplies an independent trust source or this degree of repeatability.

For another scene, pass `--part appearance` or `--index N` to the demo command with a new output folder. To inspect a missed sample or timeout, choose `--conditions failed missing delay40 delay120 skew`. The fixed marker is in the episode’s `marker_world_mm`, expressed relative to the receiving destination. The camera and auxiliary files contain no endpoint labels or applied force settings.

## Check the published files

The [checksums](SHA256SUMS) cover the deterministic results, demonstration index and quick replay. An [earlier manifest](INITIAL_SHA256SUMS) archives the original study before the input-order audit described in [the results](RESULTS.md). After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/servo_witness/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, score or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
