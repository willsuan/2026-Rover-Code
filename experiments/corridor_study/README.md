# Can a different route prevent a bad approach?

A [controller](../trajectory_study/RESULTS.md) can track a trajectory accurately right up to a step. Here the planner gets one measured start pose, a known route request and one stereo frame at departure. It can retain the request, choose a smooth detour to **the same terminal pose** or decline to depart. The input to [route selection](choice.py) has no scene geometry, ground friction, hidden delay, future sensor values or evaluation labels. This is a synthetic comparison in a static world. It has no control or transport interface.

## A geometric baseline

* [Height evidence](surface.py) comes from the same fitted plane and disparity projection used by the tracking controller. A high cell requires several supported high returns in a 3 × 3 neighborhood. Grow the region by at most one cell into other supported returns at least 72% as high. Unknown regions retain an explicit support channel. Compute distance to the measured high cells in local metres.
* [Lateral shapes](paths.py) range over 2,197 curves with offsets at ¼, ½ and ¾ of the requested longitudinal distance. Cubic interpolation fixes both value and slope at both endpoints. The candidates include the original shape. Reject options exceeding the nominal wheel travel budget.
* For a retained curve, project the six nominal low suspension ends and six tire centers into the starting camera map at 97 longitudinal stations. Compare the closest observed high-cell center to nominal capsule radius and tire half-width, plus a reserve. Check the fraction of locally observed samples in the band from 0.82 to 2.62 m ahead. Require enough evidence to compare the paths. Prefer less extra wheel travel and deviation, better support and more clearance.
* Schedule a detour against distance plus effective half-track times absolute heading change. A tapered progression over this accumulated demand reduces requested forward speed during turns. Feedback can still reach the speed limit. Re-use the [same tracker](../trajectory_study/planner.py) at 200 ms intervals. Leave both the shape and timing of an accepted original route intact.
* [The harness](experiment.py) holds all demands at zero after a pre-departure refusal. Otherwise keep the original post-contact latch to hold the response constant across comparators. Independently score every solver impact. Count any contact during the trial as a failure, including one that the slower latch missed.

This estimates proximity to **observed** high cells. The sensor cannot see all the ground or a moving object behind a foreground feature. A minimum fraction of observed cells still permits missing patches. The radius subtraction is a comparison heuristic, not a swept-volume guarantee. The projections use nominal articulation and the stopping rule is purely diagnostic. The nominal track for turning, ground plane, assumed localization quality and simulated geometry all require measurements on the actual vehicle before considering an application.

## Registered exposures and refined routes

The optional [departure survey](preflight.py) collects five actual renders at the last five 20 ms ticks of the parked history. Optical and feedback noise are sampled independently. The terminal exposure uses the original camera seed and the original measured history. The [association check](../../ros2_ws/src/rover_replay/STEREO_ASSOCIATION.md) requires matching trigger receipts, clocks, distinct nonblank images, zero requests and quiet wheel and yaw readings. A rejected window causes a hold. The study clock is simulated and processing takes zero simulated time. This cannot establish freshness after processing on real hardware.

The adjusted planner can replace the contour with the [stationary height estimate](../hazard_map/PROTOCOL.md). Only measured cells contribute to the coverage requirement. Geometric and learned estimates of an occluded edge may change proximity cost, never measurement support.

The [refinement](choice.py) takes the six lowest-cost candidates after penalizing clearance, visibility and travel deficits, and six with the best feasibility margins. Probe nearby offsets on a nested lattice. Two levels add shifts of 4.5 cm and 2.25 cm. Keep every eligible original candidate and check wheel travel and coverage again at each level. The search can miss an entire disconnected set of feasible paths. It does not prove that a declined route is impossible.

Tire models used on development include the original center projection, added samples 11.5 cm ahead and behind each hub, an intermediate padded profile and a full radial allowance. These approximate shapes are evaluated from a common nominal chassis. None gets to inspect the simulated tire primitive, hidden actuator lag or surface friction.

## Timing

[Build the optional C++17 extension](../../tools/corridor_sweep/README.md) and use the [height models](../hazard_map/README.md). Set `R` to the local experiment directory.

```sh
python -m corridor_study.runtime "$R/hazards-cache" "$R/hazards-models/context" "$R/planning-latency"
python -m corridor_study.runtime "$R/hazards-cache" "$R/hazards-models/context" "$R/planning-latency" --verify
```

The reference evaluates the original coarse lattice. The pruned variant tests the nominal route first. If that fails, bound wheel demand at 13 of the 97 stations. The length and total heading variation of a subsequence are lower bounds by the triangle inequality. Recheck every survivor at full resolution. The native variant also uses the C++ reduction. Each arm receives identical pose, route and measured inputs. The number of evaluated candidates can differ. The selected offsets, poses, feedforward requests, support, hold reason and decisions must agree. Clearance tolerance is one micrometre for interpolation roundoff.

The comparison rotates order after a warm-up. It includes contour distance generation, candidate checks, selection and scheduling. It excludes capture, computing the contour, tracking and execution. Development scenes are paired with independent synthetic routes for timing only. A verification run checks all decisions again, then recomputes the statistics from the saved durations. Timing samples cannot be recovered by rerunning the benchmark.

## Closed-loop comparison

See the [matched comparison](PROTOCOL.md) for the nine methods and success criterion. Set `R` to the root containing the previous [motion](../rover_dynamics/README.md) and [height](../terrain_forecast/README.md) models, the [rolling predictors and associated correction](../response_study/README.md), and the [stationary height network](../hazard_map/README.md). Use single-thread numerical libraries. Build the native projection and corridor extension for the reference run.

```sh
python -m corridor_study.models "$R/hazards-cache" "$R/hazards-models/geometry.json"
parts="test lag higher poor_view combined"
python -m corridor_study.panel "$R/mobility/adaptive" "$R/wheels" "$R/response-models" "$R/hazards-models" "$R/fixed" $parts
python -m corridor_study.score "$R/fixed" "$R/fixed-results.json"
```

All three support `--verify`. Independent runs can generate different partitions in parallel in the same study root. Do not write one partition concurrently. The geometry export only reads the development set. Use `--portable` for the NumPy projection and OpenCV sweep in a **separate** output directory. For a short pipeline check, run all five partitions with `--seed 518021 --count 3 --chunk 2` and a fresh destination.

The robot starts with a stationary two-second history. The runtime performs one local plan, then tracks it at 200 ms intervals. An offline software check holds simulated requests after observed tilt or non-tire contact. The first survey is hashed and checked across all arms. The journal retains the original target parameters, requested detour, poses and velocities, near-rest measurements, wheel demand, fine contact peaks and ground-contact flags. A SHA-256 per trajectory also covers measured states, applied actions, forecasts and the original target.

The scorer first verifies the dataset metadata, hashes and pairing. It reconstructs the intended reference and checks hold and request timing, terminal error, travel, contact times and the complete score. A missing or changed observation, model or result should fail verification. A manifest cannot guarantee the physical source of a sensor reading.

See [the matched results and post hoc miss diagnosis](RESULTS.md) for per-condition completion, body strikes and the remaining wheel-interaction failures.
