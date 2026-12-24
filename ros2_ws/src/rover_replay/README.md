# Rover replay

This is an offline test package in the team's ROS workspace. It can also run directly with Python 3.10+ without a ROS graph. Its only sink is a mathematical model. It has no hardware mode.

From the repository root, use a fresh environment with NumPy and pytest.

```sh
export PYTHONPATH="$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python -m rover_replay preflight --output preflight.jsonl
python -m rover_replay verify preflight.jsonl
python -m pytest -q ros2_ws/src/rover_replay/test
```

Pass `--profile FILE` before the subcommand for a stricter copy of [the closed fixture profile](rover_replay/profiles/laptop-v1.json). Unknown writers, online sinks, repeated keys, weaker ceilings and remaps fail. No dynamic class loading or plugin names come from that file.

## Semantics

- All clocks are integer milliseconds in one run epoch. Each input carries its own acquisition time. A small affine fit checks held-out clock pairs for recorded data and refuses extrapolation. Real clock qualification needs separate evidence.
- A task acquires all its resources or none. A cancel, deadline or stop removes eligibility immediately. Locks remain until a distinct, fresh post-hold rest sample. A global stop latches for the life of the executive. Verified completion also needs the skill's independent outcome sample.
- An event stores a monotone decision time and optional references to earlier evidence. Bytes are canonical JSON lines with per-source sequence and a count and SHA-256 trailer. These detect accidental changes. Source permissions and witness trust require separate review.
- Run and epoch IDs are fixture inputs. Preserve the same identity for an exact replay. Allocate a new identity on reset or changed inputs. Immutable output files accept byte-identical retries and refuse replacements. Use a local POSIX filesystem with hard links.

No synthetic test can qualify the real vehicle, its control authority or stopping behavior.

## Drive model and identification

```sh
python -m rover_replay fit-drive --fixture generated-drive.csv
python -m rover_replay fit-drive --csv generated-drive.csv
```

Use the generated header as a template for pre-aligned data. Provide a monotone, uniformly sampled trace. Each row pairs the left and right demands during a tick with the six signed wheel rates and independent body speed and yaw rate at its end. The last third stays out of the fit. The model tests 0–10 ticks of delay and fits each first-order response with Huber regression. It estimates two effective radii and one effective track. This fit cannot distinguish constant slip from radius or encoder scale. A false time alignment, wheel sign error or an unexcited response can invalidate the parameters. Assess new loads, surfaces and time blocks independently before interpreting results.

The virtual plant starts from the `sim-dev` 9cb190e4 Gazebo model's 0.14 m radius and 0.93 m track. The footprint rounds out the simulator wheel locations and excludes attachments. The four channel groups follow `drive/config/drive_config.yaml` on main. Neither the channel polarity nor the actuator electrical interface is inferred. No chip, address, pulse or real bus call is involved.

[The mock broker](rover_replay/broker.py) holds independent atomic channel groups on fixed device clocks. A wrong cohort inhibits its own client. A virtual bus failure inhibits all clients. It only tests logical isolation. Output disable, residual motion, stored energy, load retention and restart behavior need independent physical evidence.

## Capture-time localization

`python -m rover_replay fusion --seed 721` compares dead reckoning, applying delayed fixes at receipt, and the same filter correcting at capture. The input includes gyro bias, traction changes, an offset antenna, fix jumps and independent heading outliers. Both sensor streams and ground truth are synthetic.

The EKF state is planar position, yaw, gyro bias and forward scale. It retains a 600 ms window, rejects fixes aged 400 ms or older and requires capture stamps aligned to motion ticks in increasing order. It gates position and heading separately, applies a Joseph covariance update and repropagates to the current tick. The continuous local frame never receives a pose reset. It only uses new calibration estimates on later increments. Interpolation is confined to the buffered local frame. Missing, reversed or implausible motion invalidates this estimator instance.

The WGS84 conversion requires ellipsoidal height, a versioned origin and an independent control away from the origin. It is a local ENU fixture within 5 km. This is a candidate for testing a FromLL adapter. Real datum, antenna offsets, time alignment, covariances, IMU orientation, validation controls and controller lifecycle remain separate integration requirements.

## Terrain and navigation

`Terrain` takes a north-increasing row order, east-increasing columns and metre units. Unknown, over-grade, blocked and off-grid regions are excluded before weighting. Free space shrinks by a circumscribed footprint margin and cell uncertainty. Diagonal edges crossing blocked corners are forbidden. The tracker uses a bounded local look-ahead and rejects a changed lifecycle, datum, transformation owner, loss of coverage or failed localization. A staged goal only indicates position and orientation in the estimate. Its result cannot produce verified post arrival.

`python -m rover_replay terrain /path/to/study/terrain --output paths.json` uses the three 257 × 257 one-metre elevation crops in the separate build kit. Checksums are verified against the supplied source manifest. The trial flips north-first rasters and compares 36 endpoint pairs. The 18° exclusion and 10° slope cost are experimental. The new inflation is circular with subcell margins, so the distances can differ from the earlier square mask. A regional DEM cannot resolve wheel-scale hazards or substitute for fresh local observations.

### Optional native search

From the repository root, install pybind11 in the same Python environment, then build out of tree.

```sh
cmake -S tools/terrain_native -B /tmp/rover-search -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build /tmp/rover-search
export PYTHONPATH="/tmp/rover-search:$PYTHONPATH"
python -m pytest -q ros2_ws/src/rover_replay/test/test_navigation.py
python tools/terrain_native/compare.py /path/to/study/terrain
```

The default automatically uses the compiled module when available. Pass `backend="python"` or `backend="native"` to `Terrain.solve` to force the comparison. The C++ version copies the cost raster before releasing the interpreter lock. The timing script alternates order and requires exact equality of paths, costs and node counts. Its resampling interval describes timing variation in those repeated paired solves only.

## Practice post camera and local lock

`python -m rover_replay prism --seed 260334 --scenes 500 --output views.json` runs six cases per randomized camera setup. The camera renders a vertical, equilateral three-face prism using projective texture mapping, axial depth, pixel coverage and a depth buffer. Its 20 cm face and 15 cm detected square are fixture dimensions. Verify the actual marker geometry, pose, lens mode, tag IDs and mount before evaluating any physical observations.

The single-board baseline returns a **face** center. Its offset from the prism axis reflects the geometry as well as estimation error. The new [prism observer](../perception/perception/post_prism.py) checks the square, depth plane, inward normal and consistency of decoded faces. A second thin face must match the other face's predicted geometry and depth. It adds no independent position estimate. Different posts, conflicting roles, and unsupported range or depth are rejected. The level-camera assumption excludes general pitch and roll. The renderer shares the same pinhole and idealized shape assumptions. Subpixel synthetic results do not establish field accuracy.

The camera can propose better corners after a failed decode or an inconsistent fit. Extra full-frame threshold windows run only on selected failures. For inputs up to 320,000 pixels the search includes a 2× image. Map each proposal back to native pixel centers. Match all previously decoded locations one-to-one and reject conflicting IDs, additional inconsistent faces and weak geometry. Always evaluate PnP, edges and depth on the original calibrated data. A retry on the same frame contributes no new temporal evidence. The full observer takes longer in these cases. Time it under actual load before setting rates.

In poor illumination the outer panel can be confused with the black border. The v2 prism observer checks brightness transitions across fitted dark edges and compares decoded locations in a gain-adjusted copy. It accepts a smaller contour only when it stays inside the same candidate, matches the ID, center and directions, shows contrast on each side, and passes the original geometric tests. Any newly decoded location must also support the same prism. This search cannot establish that a scene contains no hidden or undecodable distractor.

`PostLock` transforms observations through continuous odometry at capture. Three consistent frames in the live time window are required. The oldest observation limits eligibility. Negative evidence clears the lock. The terminal approach uses a nearest-body-point band and an uncertainty margin, with correlated terms supported in the projection Jacobian. Any deployment would need measured covariance, surveyed footprints, motion bounds and independent arrival evidence.

## Run an approach and replay the sensors

```sh
python -m rover_replay route --seed 211 --output example --record
python -m rover_replay play example/sensors.jsonl --journal playback.jsonl
cmp example/journal.jsonl playback.jsonl
python -m rover_replay route --seed 211 --fault radio
```

The scenario includes a prior elevation model, obstacles, noisy initial pose, wheel dynamics, a traction patch, antenna offset, delayed GPS, a virtual 360° range scan, a level camera and a three-face post. A static hint with decimetre-scale error supplies an offset staging goal. Local vision takes over following staging. This is a **short approach**, with easier position hints than a search problem. Terrain shapes costs. There is no 3D rollover physics in this loop. The 180-ray coverage assumption does not describe the actual rover's sensor suite.

The controller processes observations at 50 Hz of virtual time. Camera capture and proposal generation alternate 40 and 60 ms intervals for an average 20 Hz. The synthetic image processing delay is one tick. All these times are simulation settings. The measured wall time of processing can be different. The same permission, timestamp, coverage and virtual channel checks apply on each tick. A triggered hold consumes eligibility. Any unresolved stationarity remains visible. There is no autonomous recommissioning after link recovery.

A reported arrival needs three observations, an uncertainty-bounded closest point, ten consecutive low-rate feedback samples after hold, and three distinct range checks after hold. The independent scorer measures actual virtual body clearance with a segment-distance reference, checks motion at the instant of the report and monitors the following 400 ms. It checks contacts at integration ticks. A simulated verification does not authorize motion or establish a physical stopping distance.

See `FAULTS` in [route_trial.py](rover_replay/route_trial.py) for injectors. An isolated position jump may be rejected while navigation continues. The rest are stop or refusal cases. A persistent invalid gyro leaves rest unconfirmed. Keep all attempted seeds and report when the requested injection was never reached.

The optional recording is separate from the evaluation trace. It contains the initial estimate, prior map, task, raw virtual sensors and fault schedule. [Playback](rover_replay/tape.py) requires no simulator or truth state. It runs the controller and virtual chassis from the tape and requires an identical decision journal. Use a matching Python, NumPy and OpenCV build for byte comparisons. A changed observer may intentionally diverge. A receipt indexes the outputs after all files are written.

### Rehearse a matrix

```sh
python tools/rover_lab/rehearse_routes.py --seed 357620 --count 200 --fault-seeds 5 \
    --workers 4 --output trials.json
```

This runs 200 independent synthetic approaches and injects each fault for five seeds. All attempts remain in the file, including failures to reach an injector. The script fails for missing injections, prohibited outcomes or less than 90% verified approaches. This is a regression screen for this model. The frame fallback searches additional adaptive threshold windows only when a prism result is ambiguous. It preserves the union of decoded candidates, rejects inconsistent IDs and applies the same geometry, depth and expiry gates.

## Arm calibration and contact fixtures

```sh
python -m rover_replay fit-arm --fixture generated-arm.csv
python -m rover_replay fit-arm --csv generated-arm.csv
# Optional independent physics check with mujoco==3.3.7
python tools/rover_lab/arm_physics.py --output arm-check.json --xml virtual-key.xml
```

The `arm-dev` snapshot (3268924a) integrates the requested joint rate on three axes. Its step and direction pins are unresolved. That state cannot establish measured position. The three-axis fixture tests what is reachable without a controlled wrist. The five-axis fixture adds hypothetical pitch and roll, with no independent tool yaw. All dimensions, joint limits, rates, hold assumptions, clearances and key travel are test parameters. There is no hardware controller here.

A survey row uses a unique ID, a `fit` or `check` split, measured joint angles, an independent three-dimensional tip position and a positive survey uncertainty. The robust fit estimates three lengths, mounting height and four angle offsets. Roll about an axial tip is unobservable from position, so it is excluded. The reported parameter uncertainties are local linear approximations. A held-out pose, fitted residual or low condition number cannot establish payload deflection, backlash, gravity support or field accuracy.

The analytic solver screens both elbow branches, approach direction, joint limits and singularity. The workspace contains simple conservative link envelopes, boxes and a floor. A recursive displacement bound tests intervening joint configurations. Plans include a reverse path to standoff and require fresh measured, referenced feedback and a stationary interlock. Any changed clearance needs revalidation. This fixture omits actual wiring, cable motion, chassis detail and load flex.

The optional MuJoCo experiment compares the forward kinematics on 1,000 poses and exercises a single spring-loaded virtual key at two timesteps. The compensated case applies ideal bias forces and checks two trajectory durations. The uncompensated and laterally shifted cases expose failure modes. Only the finger and switch interact in the contact model. Joint response, masses, stiffness and the 0.012 rad tracking screen are illustrative.

## Vertical practice keyboard

```sh
python -m rover_replay keyboard CUU --seed 311 --output panel.json
python -m rover_replay keyboard CUU --fault display
python tools/rover_lab/keyboard_bench.py --workers 4 --output codes.json
```

These commands need OpenCV with ArUco and MuJoCo 3.3.7. The stereo fixture is level and rectified. It estimates the panel transform using three identified corner tags, checks a fourth and then refines the pose against both images. The panel has a 19 mm nominal pitch and 16 mm key caps. The images and contacts share a virtual board but the pose solver gets only pixels, calibration and timestamps. There is no claim that the field keyboard has these markers or dimensions. Missing IDs, stale pairs or a shifted reference abort the trial.

Each attempt starts with a clear display and an explicit hands-off announcement. The solver requires a new observation before pressing. The virtual plant has different joint zeros and lengths from the fitted model. It measures all 26 spring sliders throughout each segment. A new switch edge, release, sequence, character index and exact display prefix are required after returning to standoff. The fixture derives the display from the observed edges and can inject a display failure. A real display and the judges' reset must be checked independently. Interrupted attempts stay aborted. The trace includes virtual times and tip, key and switch coordinates for review.

The default motion profile keeps the original standoff, a second checkpoint approximately 8 mm before contact and the reverse retreat. It coalesces other waypoints only when an independent sweep and a curvature bound on the tip path permit the longer chords. `--dense` restores a stop at every original approach step. The interpolation bound covers the ideal joint segment. Actual following error is measured separately in the simulation.

The default benchmark generates 40 strings including repeats, repeats four at half the timestep and injects nine faults into each of those four attempts. Limits are regression criteria for this fixture. No physical authorization, collision rating, panel survey, occlusion model, tool change qualification, or measured gravity compensation is implied.

## Pickup and delivery custody

```sh
python -m rover_replay delivery --output staged.json
python -m rover_replay delivery --fault late_slip
```

A ledger pins the item, source and destination signs, revision, mass and grip class. A skipped stage, duplicate assignment, changed order or unresolved load prevents the next pickup. The replay requires independent contact on both sides, lift clearance, measured load and sustained retention before departure. It checks the load during transit, the sign and placement at arrival, support before release and separation with a stable item afterward. A fault holds the attempt with the original order. An uncertain load must be accounted for separately.

The scripted observations exercise the decision logic and deterministic replay. Nominal masses, timeouts, load bounds, station geometry, contact and stability checks are fixture assumptions. They establish neither physical carrying capacity nor acceptable driving conditions. Use `--output` to retain every input and the decision ledger, including failed runs.

## Free-load contact fixture

```sh
python -m rover_replay pickup --output lift.json
python -m rover_replay pickup --fault slip
python tools/rover_lab/gripper_bench.py --workers 4 --output pickups.json
```

The five-axis model starts at a solved standoff. Two driven pads have to retain a freely moving rectangular handle by friction alone. Contact forces are summed in world coordinates to estimate supported load. The witness also receives clearance, relative drift, contact on each side, jaw state, target offset, release separation and object speed. The bench transfer moves the arm over a stationary base. The signs, video status and identity are scripted. The trace contains virtual ms, phase, tip xyz, object xyz, jaw displacements, bottom height above the table, drift and vertical load. Heights and displacements use metres, forces use newtons. Sampled witness decisions can be replayed separately from the physics.

The default experiment draws handle mass, width, friction, source, target, orientation and placement error, with a 12 mrad tracking screen. It checks four runs at a second timestep and tries nine faults per repeated seed. The `slip` case alters physical friction in flight. A contact or tracking fault ends the simulation. No inference about real emergency stopping or what happens after a freeze follows from this. The virtual arm assumes ideal joint bias compensation, estimated link geometry, a level bench, no cables and simple rigid pads. Load and travel limits are test parameters only.

## Suit sequence on a virtual line

```sh
python -m rover_replay suit --channel sign --output surrogate.json
python -m rover_replay suit --fault slip
python tools/rover_lab/suit_bench.py --output surrogates.json
```

Each run binds one designated surrogate and an episode before starting. Camera and audio availability, freshness, identity, link, range uncertainty and clearance remain explicit inputs. The approach stops near a supplied point. Follow accepts a fixture device event or three distinct, recent images of the same two-marker practice card. Stay, Fetch, Come and Give require fresh device events in that order. Speech and gesture inputs are logged without triggering behavior. A report of identity, an event label and a printed card do not authenticate a person.

A six-wheel response model follows a marked surrogate on a single horizontal axis. After Stay the surrogate moves away while the base holds. A conservative interval must stay beyond 20 m before Fetch and Come. Scripted load measurements feed the custody ledger through lift, return and witnessed release. The base waits inside the model's 1.8–3 m arrival band. The nominal sign scene tests short-range recognition only. Remote events are supplied digitally. It tests no actual person, suit hardware, daylight indicator, radio range, obstacle map or safe operating distance. The trace's separate ground truth is for scoring.

## Assisted service evidence

```sh
python -m rover_replay service --control drawer-close --output drawer.json
python -m rover_replay service --control button --fault indicator
```

The dry profile revokes the preceding generation before a tool and calibration change. Distinct fixture sources report rest, mounting, reference, calibration, stream and displayed mode. The synthetic clock rejects a changeover reaching ten minutes. A completed changeover is consumed by one exercise. A real changeover still needs independent timing.

Fixture cases cover drawer opening and seating, a latch, a panel, a returning button, a toggle, a dial, a quarter-turn control and a connector. An assisted observation must stay within the specified profile, freshness, travel, contact, clearance and alignment limits. Each exercise waits for detachment and stable, independent indicator evidence. The drawer checks a separate occupancy state, including the seated case before closing. The force, torque and dwell limits are invented for these regression tests. Neither real latches, service hardware, actual insertion forces, people, nor lock operations are modeled.

## Inert landscape records

```sh
python -m rover_replay site demo survey --seed 789
python -m rover_replay site import archive survey/sources/station-1
python -m rover_replay site import archive survey/sources/station-2
python -m rover_replay site check archive virtual-789 station-1 station-2 --report review.html
python tools/rover_lab/site_bench.py --output two-site.json
```

Use [the calibrated logger example](rover_replay/site/AMBIENT.md) to recompute the ambient value from counts and before/after references. The original demo still accepts a supplied ambient value. Both paths remain read-only.

The demo writes two complete example source directories and an offline report. The inputs are generated terrain imagery, reference cards, a position message and an ambient temperature reading. The sample coordinates and weather have no field meaning. A real import reads only an explicitly selected visit directory. This package cannot acquire data from an instrument.

Use the generated `site.json` as the schema example. Each run binds one epoch, profile and operator. A visit has a site, inert reference ID, positive revision, camera calibration and named captures. Use lowercase portable names for run, site, reference, captures and files. Each capture includes the same scope, a source, a unique ID, local milliseconds, bearing and separate reference bearing where applicable, a single filename and the SHA-256 of the original bytes. Use new capture IDs for changed observations and a new visit revision for an amendment. The fix and ambient JSON contain the same capture identity and raw values. Missing readings may be omitted, individual unknown values left null or absent. Unknown fields, a reused identity with other bytes and a mismatched scope fail the import.

The report includes original digests, cardinal previews, a detail frame, calibration, position uncertainty and visible missing fields. Incomplete visits remain readable and the CLI returns 2. The optional panorama assumes level rectified frames at a shared optical center and independently checked headings. The focus and exposure screens are illustrative. Card scale applies only at the card plane.

Publication uses immutable local files and a final manifest. Retry the same import after interruption. Partial assets and claims can remain but do not count as a committed visit. The store must support hard links and fsync. Keep the whole archive and compare the separately retained manifest digests on restore. File hashes detect changed contents. They cannot authenticate a sensor or operator.

## Serial budget and loss rehearsal

```sh
python -m rover_replay link --output links.json
python -m rover_replay link --fault host_stall
python tools/rover_lab/link_bench.py --output link-matrix.json
```

The profile names stand for synthetic serial rates only. The handoff separately lists the three radio review intervals 902–910, 911–919 and 920–928 MHz. Each remains unverified. Record the exact modem model and regulatory variant, permitted configuration, measured goodput, turnaround, interference and coverage separately for each. A serial simulation cannot establish any of those properties.

Each exercise shares one nonpreemptive 8N1 byte budget between 44-byte v3 intent and a separate illustrative 23-byte status load. A latest-only policy reserves the next command slot and dispatches fragments only in the remaining time. Four bytes of header are charged per diagnostic fragment. A queued 720-byte picture every 150 ms intentionally overloads the profiles. FIFO can delay commands, while the reserved queue can discard every oversized picture. The limited profiles instead request 384, 64 and 0 bytes. These are abstract records, with no implication that the payload is a usable image. A missing status or picture is a visible failure for any skill relying on it.

The aligned variant uses the known 20 ms virtual decision phase and a conservative one-way delay bound. A real clock map, propagation ceiling, confirmation and measured jitter must replace these assumptions. The gate never renews an expired grant. The downstream sink expires independently during a simulated host stall. The benchmark keeps timing failures, rejected packets and the unaligned comparison. See `tools/lease_v3` for the separate v2 worktree exercise.

## Resource and stop traces

```sh
python -m rover_replay bench load --fixture load-sample --output load-result.json
python -m rover_replay bench halt --fixture halt-sample --output halt-result.json
python -m rover_replay bench halt --csv halt-sample/measurement.csv --config halt-sample/profile.json
```

These are post-run readers. They cannot operate a device or qualify a physical test. The generated files illustrate the exact columns and profiles for a single case. Every result has `approval=false`. A flagged result returns status 2. Missing limits remain a finding. External trace owners must document clock alignment, the covered sources, observation uncertainty, instrument independence and reviewed limits. A profile reference is not proof of review.

Use a single measured, non-overlapping power inlet for the resource trace. Record nonnegative input current in amperes, voltage in volts, available and total memory in MiB, per-core and GPU percentages, temperature in °C, a throttle flag and cumulative run counters starting from zero. Net charging, multiple supplies, uncovered power paths and thermal histories require separate analysis. The reader integrates linearly interpolated wattage and finds the highest average for each complete duration, including interior extrema. CPU and GPU percentiles are weighted by elapsed time. The illustrative margins are 75% utilization at p95, at least 20% free memory, demand at most 80% of each supplied rating and capacity of 1.25 times measured energy. Unknown gaps and windows shorter than the observed sampling gap are flagged.

A halt trace covers one trigger and release with no new grant. Identify each observed supply in `rails`. The reader measures eligibility, actual output indications, rail state, load support, independent arc length, base speed, tip speed and sustained rest separately. It reports from the last pre-trigger observation and adds uncertainty for both clocks. The reported distance is observed cumulative path through the final sample. Sensor lag, unresolved motion between samples and incomplete instrumentation can invalidate a bound. Synthetic reference thresholds are never operating limits.

## Review a run as typed ROS 2 records

Use the standalone [lab dependencies](../../../tools/rover_lab/requirements.txt) in the environment that created the tape. The exporter requires an identical journal. A changed numerical library can change an estimate even if the commands match. Keep the original tape and record a new run under the other build when studying drift.

```sh
python -m rover_replay route --seed 211 --record --output example
python -m rover_replay exchange example/sensors.jsonl --output review-sqlite
python -m rover_replay exchange example/sensors.jsonl --output review-mcap --storage mcap
```

Open `review-mcap/review/review.mcap` with an offline viewer or inspect either bag as data. In a separate sourced ROS 2 environment containing the compiled interfaces and this package, run the independent native decoder. It needs no standalone bag wheels.

```sh
ros2 run rover_replay rover_replay check-exchange review-sqlite
```

The files contain untrusted proposals and synthetic feedback for review only. All channels live under `/offline/review/`. No ROS context or transport is started. The SQLite verifier uses the installed message types to decode each record and round-trips the generated action goal, feedback and optional result. Read only trusted, locally produced recordings. The receipt detects accidental changes. It cannot authenticate a source.

- `intent` contains the original proposal when a new drive frame was generated. `decision` samples the virtual sink on every step, including suspended ticks. A disabled decision has no selected source and uses `UINT32_MAX` for unknown ages. An eligible request may be zero.
- `feedback` separates the gated request, the left and right mock bus reports and six simulated encoder rates plus a gyro. Units travel with each quantity. The two uncertainty values on measurements describe injected white noise only. The gyro also has a fixed bias. Exact model requests and reports use zero. A mock bus report never confirms physical feedback.
- `local` and `global` contain estimates only on filter updates. `observation` records acquisition time, pairing error and a conservative planar position variance in odometry. Axes without a usable variance carry 1e6. Only x and y are used. No calibrated detection probability exists, so the unused score is zero. Invalid views stay visible.
- `mission` and `evidence` bind claims to events in `journal.jsonl`. `task.json` describes the virtual action. Missing rest evidence leaves the action open with no result. The checker reconciles timing, ownership, measurements, state and evidence. These are checks on internally consistent synthetic logs. Hardware arrival, DDS behavior and ROS action server behavior remain untested.

### Scale-card check

The terrain camera expects one known, nearly face-on marker. The [reader](../perception/perception/scale_card.py) measures refined edges in the original pixels. It keeps multiple threshold scales and a smaller marker grouping distance to preserve nearby candidates. A second decoded card, mismatched ID, short side or distorted square leaves scale unavailable. Apparent metres per pixel apply only on the reference plane. Shadows, tilt, lens distortion and occlusion can invalidate this estimate.

Run `python tools/rover_lab/scale_bench.py --seed 80560 --trials 250 --output scale.json` from the repository root. Each trial count applies separately to each of five generated cohorts. Compare the default corners, a narrow single-window alternative, and the selected multi-window refined detector on the same frames. Check negative acceptances first, then detection coverage, scale error for accepted positive views and CPU latency. A single window was fast and missed some conflicting cards.

## Installed navigation rehearsal

Build with ROS 2 Humble and the workspace dependencies in `package.xml`. From the ROS workspace, select `rover_interfaces perception rover_replay rover_bringup` with colcon, then source `install/setup.bash`. The linear algebra and vision wheels in the standalone environment are separate from the ROS installation.

```sh
ros2 launch rover_bringup replay.launch.py
ros2 run rover_replay rover_replay nav-check --starts 20 --output nav.json
# From the repository root in the same sourced environment
python tools/rover_lab/nav_starts.py --attempts 20 --output fresh.json
```

[The launched profile](../rover_bringup/launch/replay.launch.py) has one fixed process. The exercise uses generated message classes and native ROS serialization in memory. It creates no node or transport. The local planner and kinematic integrator stand in for servers and the plant. Fresh processes can benefit from filesystem caching. Runtime includes interpreter startup and a complete fixture matrix.

A synthetic WGS84 ellipsoid control point checks axis order and a revisioned local ENU origin. Each test checks four lifecycle responses, a single declared writer for each required transform and a known occupancy grid. The grid origin is a cell corner. The planner uses cell centers. Unknown cells are forbidden. A simulated action uses one specific goal ID. Duplicate submissions, unrelated and wildcard cancellation, invalid setup, mid-goal failures and a pending cancel are exercised. Staging is separate from verified post clearance. The test cannot establish actual transform publishers, service availability, map quality, transport deadlines, stopping or field readiness.

### Check a committed instrument observation

`python -m rover_replay inspect-site ARCHIVE virtual-789 station-1 --native --output reading.json` cross-checks the ambient and GNSS records against the archived originals. Omit `--native` outside a workspace with built ROS interfaces. This option serializes and deserializes the installed `SiteReading` type in memory.

Only a complete visit emits a valid scalar. An incomplete visit returns its flags and a null reading. The probe reading uses the original epoch and capture time. The recorded uncertainty is a standard uncertainty in degrees Celsius. Its frame is empty because the scalar is not spatially registered. Each raw key is the SHA-256 of the archived file. GNSS and its stated accuracy remain separate source evidence, never a calibration of the ambient reading. No message is sent.

### Inspect a fixed-base transfer

`pickup` with `--output` also records the calibration survey, original load observations, contact trace, custody ledger, any plant abort and a separate 300 ms holding period. Run these in order, using a physics environment for the first line and optionally a sourced ROS workspace for the second.

```sh
python -m rover_replay pickup --seed 362 --output transfer.json
python -m rover_replay inspect-pickup transfer.json --native --output inspection.json
```

Omit `--native` for the same evidence checks without ROS. The inspection replays the observed load transitions, checks positions and sensor values, projects the stationary arm transfer onto an isolated executive, and tests the native `Manipulate` request, feedback and result codecs when present. This is a reconstruction after the run. There is no connected server or execution request.

Travel here means moving the free item with the arm on a fixed fixture. A moving base invalidates the transcript. A blocked initial sighting has no goal. A lost grip keeps the resources reserved. Settling alone cannot release an uncertain load. A verified transfer needs support, open jaws, a clear tip and placement within 45 mm, plus the last six 20 ms samples of the post-hold window within these illustrative norm limits.

| Observable | Bound |
| --- | ---: |
| Arm joint rates | 0.005 rad/s |
| Jaw rates | 0.001 m/s |
| Item speed | 0.003 m/s |
| Item angular speed | 0.03 rad/s |

The virtual servo holds its last reference with gravity compensation. The limits are fixture hypotheses. The independently evaluated post-hold samples use the same simulated plant. They cannot demonstrate a physical stop, certify a tolerance or establish safe behavior after loss of power.

For an optional feedback comparison in the virtual fixture, `pickup --effort-n 9.2` records both simulated slide forces after closure. The loop trims both positions together at observation times and verifies two-pad support before each adjustment. It cannot increase the nominal 26 mm command by more than 4.5 mm. Release scales the trim down with opening. `inspect-pickup` recomputes the feedback history from the logged forces. This is an experiment with the modeled actuator gains and travel. Do not adapt these settings to a physical tool without measured drive, jaw, material and feedback limits.

### Retain a free load while driving

```sh
python -m rover_replay carry --seed 211 --output carry-example
python -m rover_replay check-carry carry-example
python -m rover_replay carry --seed 211 --fault host_and_load --output carry-loss
python -m rover_replay check-carry carry-loss
```

The arm closes on an inert free block, proves clearance and retention, then pauses its path at the lift pose. Each 20 ms drive interval advances the load ten physics steps. The body-frame approximation applies the inertial effects of chassis acceleration, turn rate, yaw acceleration and relative motion to the load. Only the retention interlock reaches the drive controller. The stored route input carries the stop bit, with no privileged vehicle poses. A simulated independent inhibit latches a stop even when the route process is suspended. Loss of retention ends trusted load simulation. Chassis braking continues without any new permission to release. Later settling samples from that failed fixture do not recover the task.

Navigation has to confirm the destination post and rest before the arm may present the load to the second sign on the virtual deck. A completion further needs the release and post-hold evidence. `check-carry` recomputes the journal from the sensor tape, matches the drive ticks to custody evidence and checks the final state without running the physics engine. A correctly reproduced hold is still a failed task. See `tools/rover_lab/mobile_bench.py` for repeated experiments.

The deck and wrist are hypothetical. This planar test couples vehicle motion into a free payload only. It assumes the deck stays level and the arm servos compensate the remaining dynamics. It omits chassis pitch and roll, traction changes under load, arm flex, external unloading, real actuator inhibition and actual stopping distances. The GNSS and camera inputs, station signs and interlock are simulated.

For mobile placement, compare the last 100 ms of load-clearance measurements before departure and at confirmed rest, with the same arm hold pose. Reject missing, moving or inconsistent measurements. A small drop in the jaws offsets the wrist at the final descent by at most 5.5 mm. This fixture uses a 3 mm allowance for compliance and tilt. An evaluator records the sum of normal forces between the block and deck at each physics step from descent to the terminal decision. These samples never enter the correction. The checker can also read the earlier 1 mm allowance profile. The geometric target, 12 mrad tracking limit and support tests stay fixed. The arm recomputes IK and collision checks after the drive. Use `--fixed-height` on `carry` or `mobile_bench.py` for a matched comparison. With height adaptation, the mobile controller brakes at 92% of the joint chord before the final descent. Both segments follow the same collision-checked path with a fresh zero-speed endpoint. The last segment takes at least 1.10 seconds. Use `--direct-descent` to preserve the offset and remove that intermediate stop, or `--fixed-height` to disable both changes. These flags are for offline comparisons.

The model's soft contacts can creep. Verify the assumed height measurement, deck datum and real gripper slip separately.

## Replan around obstacles missing from the prior

```sh
python -m rover_replay route --mapping --layout double --seed 211 --record --output detour
python -m rover_replay play detour/sensors.jsonl --journal repeated.jsonl
python -m rover_replay route --mapping --layout wall --seed 211 --output impasse
```

Use `none`, `near`, `ridge`, `bend`, `double`, `wall` or `terminal`. Omit `--mapping` for the fixed-prior policy with the same obstacles and independent stop screen. The controller receives the same initial terrain in both cases. The evaluator alone knows the additional cylinder positions. The separate `evaluation.json` contains truth, the initial route and any replacements. The v2 map tape stores the original prior and sensor inputs with the policy selection. The existing v1 tape selects the fixed-prior policy.

At staging, project each accepted range scan using odometry at capture and the current local-to-map transform. The bounded overlay integrates at most once per 120 ms. A return within six metres adds an exclusion immediately on that integration. The cell can clear after three to five new scans in which both bracketing rays clear its half-diagonal plus 35 mm. Time alone never removes a hit. Historical free labels become unknown after 600 ms. Free observations cannot remove surveyed exclusions, grade limits or the footprint margin. Keep the latest overlay even when no new solution is required.

If a new exclusion breaks the remaining path, use the same goal, slope cost and original deadline. During replanning only, add a quadratic cost inside 0.45 m of the hard clearance limit. The default weight is 10 at 0.40 m inside this reserve. Use `--detour-weight 0` to disable that extra preference. The blocked set never depends on the weight. A replacement requests zero speed in that cycle. Missing coverage, cancellation, exhausted replans and unresolved obstructions stop the exercise. The terminal approach still depends on the expiring camera lock and range witness. Unknown cells beyond the measured area are only provisional routes over the surveyed map. Every proposed motion still needs independent fresh local coverage.

This example assumes a **virtual 360° scan**, 180 rays, ideal known mounting, wide opaque cylinders, an eight-metre sensor horizon and a bounded low-drift map. It does not establish that a real camera covers the same space. The overlay is a quantized inverse sensor model. It does not represent small debris, overhead geometry, cliffs, moving people, tilt or ambiguous ground returns. Never substitute a front-only camera image with absent sectors labeled clear.

## Ground support from axial depth

[GroundView](rover_replay/ground.py) projects metric left-registered depth through a measured-in-principle rigid mount. The included downward-facing camera and its dimensions are a **new hypothetical fixture**. The post camera, the synthetic 360-degree sweep and this ground camera are separate instruments. The installed field of view and timing remain unknown. Check the full swept volume, blind areas and close-in returns before considering a physical architecture.

* A 0.10 m grid marks observed support, positive steps, negative steps and unknown cells. Reweighted plane fitting around a body-ground reference allows modest continuous grades. Sparse, contradictory, invalid or missing ground cannot supply clearance. The tested strip spans the inflated vehicle width. Its bound removes one cell for partial visibility plus a 35 mm allowance. This allowance is a simulation parameter.
* `Patch.tighten` intersects the estimated forward bound with existing fresh coverage. Observed steps can also reduce swept clearance. Neither source lends the other a newer time. The intersection cannot invent rear coverage, satisfy a stale source or replace the original gate. A frame with no acceptable reference provides no estimate.
* From a repo-root shell with `ros2_ws/src/perception` and `ros2_ws/src/rover_replay` on `PYTHONPATH`, run `python tools/rover_lab/ground_bench.py /tmp/ground.json --seed 710588 --count 300`. It evaluates an independent ray/face renderer, inverse-depth noise, pose offsets, dropout and spikes. The evaluation time uses a synthetic clock. Wall timings exclude rendering and ray setup.
* In 3,300 generated cases at 384×240, the fixed level-ground assumption supported 1.4 m in 369/1,200 passable views. Fitting a local plane supported 1,199/1,200. An initial variant overestimated the distance before a step or missing region 508/1,500 times, by as much as 69 mm. Accounting for partial cells reduced that count to 0. The observer withheld support in all 600 blank or excessive-grade trials. In 158 of the 1,500 edge cases a valid reference could not be fit. A refusal is useful here, but it does not locate the edge. The simulated depth generator does not exercise real stereo matching, dust, glass, tall vegetation, suspension deflection, or actual stopping.

## Behind the hill

The [2027 rules](https://drive.google.com/file/d/1rsKkkrWkLyB8JmJG5VgD8T7EQ4WewH5A/view) place one target behind a hill. Obstructed line of sight and total radio loss are different conditions. The following scenes simulate complete loss of the C2 channel at a location. They say nothing about RF propagation at the site.

```sh
python -m rover_replay route --seed 211 --layout double --mapping --supervision required
python -m rover_replay route --seed 211 --layout double --mapping --supervision bounded --record --output hill
python -m rover_replay play hill/sensors.jsonl
python -m rover_replay route --mapping --supervision writer
python tools/rover_lab/shadow_routes.py shadow.json --seed 730355 --scenes 30 --faults 10 --workers 3
```

`off` preserves the existing exercise. A selected writer link failure (`--fault radio`) always revokes the command. The additional `required` and `bounded` exercises carry a separate C2 status. Both keep that local writer link mandatory. Only `bounded` permits an outage in the nominal approach. The sensor tape stores the segment before the first tick. Run, epoch, local generation, task, target and source must match. Loss at startup fails. Reconnection cannot select a different writer, refresh the segment, change the task or unstop the vehicle. No routine here transfers control to a remote peer.

After loss the example motor request is bounded by the original grant, a 25 s limit from the previous positive observation, a local health stamp under 80 ms, progress, localization, map, range and device deadlines. The spatial margin includes a circular body, three times horizontal position uncertainty and an illustrative braking allowance. The 0.8 m/s speed bound, 0.8 m/s² braking term, thermal flag and 15 s energy reserve are simulation hypotheses. A valid record still requires the onboard stop-path input, healthy localization, aircraft parked and fresh obstacle coverage. The red and flashing-green fields in evaluation are proposed indicator states only. There is no teleoperation, blue-mode control, physical LED or C2 acknowledgment.

`flapping` tests intermittent reception. `early` and `edge` test loss outside the segment and inside its stopping margin. `time` bounds the segment to 600 ms despite a reconnect. Other cases inject an absent first contact, inadequate power, overheating, frozen health, failed local stop path, explicit stop or cancel, failed writer, incomplete coverage, missing fixes and stalled wheel response. The result includes commanded ticks while unreachable and a separate truth-based check of the envelope. Zero faults observed would still require independent review of the segment, the ability to stop, actual reserve and footprint margins and the response to absent communications before use.

## Stop and return along explored ground

```sh
python -m rover_replay recall --seed 211 --layout double --at-ms 25500 --record --output back
python -m rover_replay play back/sensors.jsonl
python -m rover_replay recall --metres 3.5
python -m rover_replay recall --fault old
python tools/rover_lab/recall_routes.py results.json --scenes 20 --faults 10
```

The mapping fixture records a short, ordered trail of estimated positions in the local ENU frame, including detours and motion while braking. The command cancels the post attempt. Resource release needs measured rest. This experiment adds a second confirmation after rest, with the original task, generation, request and distance, within three seconds of the first order. Both are explicit fixture inputs. No automatic confirmation comes from the policy. A real operator protocol and treatment of this sequence under the rules require review.

A return is a new task with a new permit, handshake, output generation and shorter deadline inside the original mission window. It requires a working command link. The earlier blackout option never applies. The tracker turns to face the recorded route, follows the ordered centerline and checks fresh local range and a short prediction. A newly blocked path holds. It cannot plan an untraveled shortcut. The optional distance is measured from the post-braking position along the recorded arc. Missing trail, excess distance, a reused confirmation, poor localization or failure to make progress cannot authorize motion.

After the return hold, three fresh GNSS measurements with antenna offset and separate wheel/gyro rest evidence are required. Fixes share a source with the estimator and cannot detect every common bias. A return never earns a marker arrival. The version 4 tape replays both tasks. The single-post bag exporter refuses multiple tasks.

### Independent scoring

The evaluator alone keeps all true center positions. It measures endpoint error and ordered separation from the reversed truth trail, clipped at the requested distance. [Discrete Fréchet distance](rover_replay/path_score.py) checks every sample of both curves, allows dwell and enforces order. A nearest-point cursor is also recorded as a diagnostic. On a hairpin it can stay on the incoming branch while the rover departs. The house criteria are ≤0.35 m endpoint error and ≤0.33 m maximum ordered separation, measured rest, no contact, no unintended movement and no arrival indication from a return. These describe simulated center positions in a static scene. They do not establish wheel or body swept-volume clearance on the actual vehicle.

### Sharp reversals

A detour may double back on its own entrance. The tracker checks local headings over adjacent segments and a 24 cm chord on either side, then clips its look-ahead at the strongest nearby reversal. It requests zero near the vertex and needs five low-speed feedback samples before advancing to the departing branch. This pause cannot refresh a task permit or waive clearance. The comparison keeps the same 33 cm path limit and endpoint checks for both controllers.

On the development comparison (seed 731175, 20 scenes × five layouts × two lengths) the earlier tracker completed 194/200 and the split tracker completed 200/200. Two late fault injections were never reached by the original. Re-evaluating the original trails with an ordered alignment changed no decision journal. Nine nominal cases previously flagged by the greedy diagnostic were within the ordered limit. In the new set (seed 759740, 40 scenes × five layouts × two lengths), the split tracker completed 400/400. Ordered separation p95 was 0.148 m and final center error p95 was 0.144 m. Each of 160 separate fault trials held. All scenes use the same sensor and plant families. These counts do not predict success probabilities outdoors.

## Experimental mount survey

[Mount fitting](rover_replay/mount.py) accepts bytes of a `rectified-mount-v1` JSON document. [The test fixture](test/test_mount.py) shows the exact fields. Use `solve(raw)` on already paired, static, independently surveyed groups. Each row of `points_m` is in the named reference frame, matched in order to rectified left pixels and measured optical-axis depth in metres. Use `null` for absent depth. Images, metrology and standstill are external prerequisites. Supply the identifier and digest of each acquisition. The fitter cannot verify an absent source file.

The RANSAC estimate uses fit groups only, followed by whole-group rejection and Levenberg–Marquardt refinement. The transform maps left optical coordinates into the reference frame. The sensitivity matrix is ordered as metres in reference axes followed by a local rotation vector in radians about the camera origin in the same axes. Dropping individual groups cannot expose common calibration biases. Held-out pixel and depth reprojection screens do not update the fit. Any recommendation here is for further review only. The six tests use numeric fixtures. No physical calibration, image importer, timing validation or live transform publisher is included.

## Stationary camera leveling

Use [Horizon](rover_replay/horizon.py) to check a recorded, rectified, registered grayscale and axial-depth pair against **one** grouped base-link survey, serial number, calibration ID and stationary accelerometer reading in base axes. Fit the survey with the constructor. An unreviewable fit cannot yield a virtual camera. A numeric example with separate fit and check panels is in [the synthetic survey generator](rover_replay/virtual_survey.py).

The warp rotates rays about the optical center into a gravity-aligned frame with the same intrinsics. Interpolate luminance, sample depth with nearest neighbors, and transform axial Z for the new ray direction. A missing ray remains unsupported. The virtual camera has a distinct calibration ID and **zero planar mount**. Compose the capture-time horizontal base pose with `Leveled.optical_origin` exactly once before passing it to the local observer. The reported height uses an assumed local base height. A sloping or uneven support surface can invalidate it.

The fixture rejects an inconsistent epoch, age of 200 ms or greater, a depth or gravity offset including time error above 10 ms, and gravity magnitude or inclination outside a narrow test envelope. The caller must also expire the result at the earliest dependent deadline, check the direction and extrinsics of the accelerometer, and independently establish rest. Linear acceleration, a stale calibration and an erroneous height can pass a magnitude test. There is no live transform writer, tool enable or hardware approval.

[Whole-trip evidence](PASSAGE.md) describes how a brief recorded event, missing history or expired final observation prevents confirmation in the disconnected post study.
