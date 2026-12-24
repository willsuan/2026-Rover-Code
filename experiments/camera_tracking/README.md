# Paired tracking without wheel sensors

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Response study](../visual_response/PROTOCOL.md) · [Observer](../visual_motion/README.md) · [Scoring rules](../corridor_study/score.py)

The departure survey uses a single simulated depth image to select a common reference. The seven arms then run in separate simulated vehicles. The next measurement depends on the actual command that each one issued. The feedback and predictive comparisons use the same time limits and full contact recorder.

## Boundaries

| Module | Consumes | Emits |
|---|---|---|
| [Policy](policy.py) | Current local target, commands and measured motion up to the completed block, previous proposal, optional selected response model | A simulated 20-step plan and optional predicted path |
| [Scene](simulate.py) | Course draws, stationary sensor calibration noise, optical model and commands | New sensor data at each step, mechanical outcome and fine impacts in a separate record |
| [Archive](archive.py) | One strategy and one independently seeded set of drives | Immutable groups with actions, physical traces, sensor evidence and fingerprints |
| [Audit](audit.py) | Completed gyro intervals, optical features, previous requests and the surveyed route | Reconstructed steering decisions and verification of the full proposals and predicted paths |
| [Score](score.py) | Goal, mechanical reports, poses, forces, estimator record and timestamps | Contact-free arrivals, disagreement and repeated-condition checks |

No component offers a transport or a hardware sink. The audit consumes only the initial pose for autonomous arms. It checks the exact command at each 20 ms opportunity, including asynchronous holds. It cannot inspect the future observations when requesting the next plan. The scorer independently checks the launch origin and actual decision times, recomputes the measured path from velocity, and reports trajectories that fail the terminal and contact conditions. The archive verification also rerenders the input pixels from the simulated mechanics.

## Local reproduction

Use the same environment as the [camera experiment](../visual_motion/README.md). Build the native projection and footprint code from the [corridor setup](../corridor_study/README.md), or use `--portable` for all archive calls in a new output folder. The initial survey uses only that geometric projection. All the trained inputs for the motion estimator are in the repository. The two new predictive variants require a frozen [response selection](../visual_response/PROTOCOL.md). Run these commands from the repository root using a POSIX shell after setting the experiment Python path and limiting numerical threads.

```sh
r=run
python -m camera_tracking.archive "$r/camera-tracking" local fix camera fixed identified
python -m camera_tracking.archive "$r/camera-tracking" learned blind --response "$r/vision-samples" "$r/response-camera" "$r/response-choice.json"
python -m camera_tracking.score "$r/camera-tracking" "$r/camera-tracking.json"
python -m camera_tracking.audit "$r/camera-tracking" "$r/camera-actions.json" --response "$r/vision-samples" "$r/response-camera" "$r/response-choice.json"
python -m pytest -q experiments/camera_tracking
```

Append `--verify` to each replay, score or audit command. The archive resumes missing groups unless verifying from scratch. Use distinct methods or parts in separate workers. For a quick four-case plumbing check use `--pilot` throughout with a separate folder and pilot response weights. The pilot exercises a partially trained forecast with the full stereo observer and cannot estimate the effect of training. No result from the pilot contributes to the independent score.

The simulation provides common measurement timestamps. It does not charge the controller for camera transport, synchronization or computation. A real stereo stream would need measured exposure timing, body orientation and extrinsics. The recorded no-encoder condition constrains sensors reaching this controller. The simulator's own virtual wheel servo still has internal access to mechanical state. This study does not show that wheel feedback can be removed from a motor controller.

## Matched latency on recorded decisions

[Benchmark](bench.py) takes the camera feedback arm's completed histories from the combined drives. The source remains fixed. At blocks 0, 26, 44, 62 and 70, where available, it compares the fixed and identified predictors with all three neural architectures. Every method receives the same measured history, goal and previous proposal from the recorded controller. These choices are scored for computing cost only. They never affect later inputs. This avoids measuring one controller on all the difficult full drives and another on easier early exits.

```sh
python -m camera_tracking.bench "$r/camera-tracking" "$r/vision-samples" "$r/response-camera" "$r/response-choice.json" "$r/camera-bench.json" "$r/camera-ms.json"
python -m camera_tracking.bench "$r/camera-tracking" "$r/vision-samples" "$r/response-camera" "$r/response-choice.json" "$r/camera-bench.json" "$r/camera-ms-repeat.json" --verify
```

Order and preceding method are balanced in blocks of ten comparisons. Each wall-clock call runs the full decision interface from decoded motion estimates. It includes the history encoder, candidate generation, predictions, derivatives, least-squares update, cost evaluation and plan choice. A separate instrumented pass times one history fit and two rounds of 21 finite-difference probes followed by three line-search proposals. Both paths must agree on every selected command, path and objective. Sensor capture and odometry take additional time. The timings do not include either, scheduling on the target board, the transport or the motor response.
