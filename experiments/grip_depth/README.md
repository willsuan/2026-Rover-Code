# Metric grip proposal experiment

An offline test of whether a short-range depth crop can help distinguish a practice pick from tools with similar handles. The runtime inspector needs only NumPy and OpenCV. Do not connect this experiment to motion or treat a passing score as an instruction to grasp.

## Reproduce in an isolated environment

From the repository root, use Python 3.11 and install [the experiment dependencies](requirements.txt). The ONNX export uses the Torch 2.8 legacy exporter with explicit opset 17. Use a new output directory for each run.

```sh
export PYTHONPATH="$PWD/experiments"
out="$(mktemp -d)"
python -m unittest grip_depth.test_study
python -m grip_depth.dataset fit "$out/fit.npz" --workers 3
python -m grip_depth.dataset tune "$out/tune.npz" --workers 3
python -m grip_depth.model "$out/fit.npz" "$out/models"
python -m grip_depth.score freeze "$out/tune.npz" "$out/models" "$out/cutoffs.json"
python -m grip_depth.dataset test "$out/test.npz" --workers 3
python -m grip_depth.score evaluate "$out/test.npz" "$out/models" "$out/cutoffs.json" --output "$out/test"
python -m grip_depth.edge "$out/models" "$out/cutoffs.json" "$out/test.npz" "$out/edge"
```

`--device cuda` on the model step selects GPU training if PyTorch supports it. Record hardware, numerical versions, seeds and all model hashes. Floating-point training results can differ across machines. Never combine weights and cutoffs from different runs.

## Measurement design

- Each key renders a positive and a negative using the same viewpoint, surface, illumination and noise. The image is a 160 by 160 stereo crop. Projected solids, visibility, occlusions, disparity noise and missing depth produce the virtual observations. The approach assumes a flat support plane and a rectified crop with equal focal lengths and principal point (79.5, 79.5).
- The estimator receives only RGB, axial depth in metres and focal length. It fits the support plane, finds a raised component, estimates a shaft and scores a geometric template. It proposes a visible point and an unoriented shaft axis. Its location is a surface observation. It cannot establish a jaw opening, underside clearance or load stability.
- All decision rules see the same candidate. A small network shares features for head identity and grip validity. Training uses paired ranking and a branch focused on the center of the grip. Three seeds provide a disagreement score. The joint score combines that result with the nominal projected head match.
- Select a threshold for each score on the 1,440 tuning pairs. The strict screen allows zero false tools and zero wrong points there. A second screen permits one of each. Never retune on test results. Report correct points within the visible central upper strip, accepted off-strip points, accepted negatives and abstentions. A complete pair requires both a correct point and rejection of its matched negative. Resample complete pairs within appearance groups for descriptive intervals.
- The 2,700 evaluation pairs include three new heads, two unseen views and a centered wedge resembling the target. The same simplified renderer supplies all splits. Results measure synthetic discrimination only. Earlier RGB-only studies used different inputs, labels and geometries, so these scores do not establish an improvement on those studies or the actual hammer.

## Offline inspection

`python -m grip_depth.shadow "$out/edge" crop.npz` accepts a NumPy archive produced locally without pickled objects. Include `rgb` as RGB uint8 H×W×3, `depth` as float32 axial metres with NaN for missing pixels, scalar `focal` in pixels, `calibration` as a nonempty string, `pair_skew_ms` as an integer magnitude from 0–10 and string fields `mode=rectified_axial_m` and `frame=optical`. Supply an already registered centered crop. Neither skew nor registration can be inferred from these arrays. Audit the original timestamps and intrinsics before interpreting a score.

A real comparison needs a measured inventory, distinct training and held-out sites, missing and reflective surfaces, nonplanar ground, unknown tools, physical grasp margins, verification by custody sensors and timing on the selected host. Count every abstention and failed proposal. A synthetic cutoff is never deployment approval.

## Measure centering separately

`python -m grip_depth.center_trial "$out/edge" "$out/cross_section" --workers 3` uses new scene keys and the frozen strict joint cutoff. The extra estimate fits the local upper surface from measured depth around the candidate. It assumes a flat supporting patch and a nominal 32 mm handle height. Visible strip accuracy can hide a large metric error. Compare perpendicular distance to the true axis for **the same accepted pairs**, and also report any additional abstentions and all off-strip points.

The offline inspector reports both the original pixel and a separate `cross_section` result. A failed correction never silently becomes a corrected point. Neither estimate includes hand-eye calibration, approach clearance or grasp confirmation.

## Free-tool simulation

The separate contact study needs the `rover_replay` package on `PYTHONPATH`, OpenCV, NumPy and MuJoCo 3.3.7. Run `python -m grip_depth.contact "$out/edge" contacts.json --workers 4`. The original network and cutoffs stay frozen. The inspector consumes pixels and axial depth. A calibrated level support plane maps its point and axis to a hypothetical arm frame. The independent simulator supplies a free rigid handle, stem and approximate head. It estimates loads from contacts and requires a complete lift, carry, placement and release. Clearance is measured at the lowest part, including the head.

This is a conditional simulation on positive detections. Each rejected target counts as a missed opportunity. Every paired negative is inspected and an accepted negative counts as a wrong tool. Negative contacts and surrounding clutter are not simulated. Rendered geometry and the three-box proxy differ. No link to an actual gripper or motor controller exists. The absolute rates are sensitive to friction, active force, proxy inertia and unobserved arm parameters.

`--profiles original centered velocity feedback higher` selects an ablation. The original uses the proposed depth point. Centered switches to the cross-section point. Velocity adds a damping feedforward term and a quicker quintic motion. Feedback adds a bounded roll correction during the entire transfer. Higher adds 25 mm of standoff, bringing the lift to 108 mm. Tracking always uses the unmodified joint reference. A 12 mrad following error or less than 40 mm of measured whole-tool carry clearance still fails. Compare roll torque as well as success and time. The fixture's instantaneous feedback and bias compensation may be unachievable on hardware.

## Revisit study

```sh
python -m grip_depth.multiview "$out/edge" views.json
python -m grip_depth.multiview "$out/edge" lift.json --physics --seed 841293 --per-style 54
python -m unittest grip_depth.test_contact
```

Three virtual cameras share a fixed table origin, clutter, object, material and orientation. The first uses the original sampled optics and pose. The second and third change distance, azimuth, tilt and sensor noise. Selection uses the same frozen strict joint cutoff and a valid cross section. `first` uses only the first view. `revisit` uses the earliest valid reading. `best` prioritizes agreement and then confidence, rejecting conflicting reads. `two` also requires a supporting view. The chosen point always belongs to one actual observation. Different policies may use the same simulation for identical inputs. The view count is the number of positive views the policy would need. The analysis renders all three and does not model camera travel time or view acquisition risk.

These are hypothetical calibrated poses. Verify visibility, feasible camera placement, accumulated positioning error, object motion, latency and obstruction before interpreting a second view as available. The narrow test scenes cannot establish a rate for arbitrary tools.

## Grip balance

`python -m grip_depth.balance "$out/edge" balance.json --seed 1985270 --per-style 72` compares the original selected section with an observed section 24 mm closer to the inferred head. It keeps the first grasp when the candidate is unavailable, unsupported or laterally inconsistent. A separate release offset accounts for the change of grasp point. The independent placement zone stays fixed. The model uses no information about the real center of mass. Count out-of-strip decisions even if the simplified physical proxy completes the transfer.

## Independent visibility guard

A six-channel, 32×32 encoder-decoder scores whether a proposed pixel is on a visible upper grip surface. It receives RGB, local contrast, height above the calibrated table and valid support. The training renderer can add a separate obstruction near the handle, including surfaces close to the nominal grip height. The label is a dense visibility mask and never enters the input tensor. Scene numbers are disjoint across splits. Half the examples use the additional obstruction. Report results for each group separately.

```sh
for split in fit tune test
do
  python -m grip_depth.surface "$split" "$out/surface-$split.npz" --workers 3
done
python -m grip_depth.surface_model train "$out" "$out/surface-net"
python -m grip_depth.surface_model test "$out" "$out/surface-net"
# Include the rover_replay package in PYTHONPATH for the following steps.
python -m grip_depth.guard_trial "$out/edge" "$out/surface-net" "$out/ordinary.json" --physics --workers 4
python -m grip_depth.guard_trial "$out/edge" "$out/surface-net" "$out/cover.json" --cover --seed 9385300 --workers 4
```

The training command accepts `--device cuda` for a suitable isolated environment. The tuning rule rejects at least 95% of known invalid recentered pixels on the tuning split. This is a finite sample criterion. Evaluate ONNX decisions separately from the PyTorch reference and keep the threshold with its model. The final trials compare the observed headward selection with and without the veto. If it rejects a shifted point, the original point must pass its own check before selection. Another view is considered only when no valid choice remains. Presence of a visible pixel cannot rule out obstacles elsewhere along the approach. Extra obstructions affect image visibility only, so the cover challenge is intended for vision testing. A meaningful transfer needs both a labeled valid point and a verified physical result in the fixture.

## Paired head and surface check

The [paired head classifier](head_model.py) learns tool identity from two independently reconstructed head crops. A shared encoder forms two embeddings. The combined classifier sees their mean and absolute difference. The loss also checks the label from either view alone. Training and tuning include the previously studied tapered and notched shapes. Fork, offset mallet, hoe and crossbar stay out of both. A paired negative shares the target's placement, lighting and clutter. A view without geometry is omitted from classifier training and counted in end-to-end trials.

From the repository root set the same package paths in the training and evaluation environments. Generate the data using the standalone replay dependencies. Use the pinned PyTorch environment for fitting and export. For a CPU-only inspection use NumPy and OpenCV. A contact study additionally needs MuJoCo.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python -m unittest grip_depth.test_burst grip_depth.test_contact
python -m grip_depth.head_data "$out/head-data" --workers 4
python -m grip_depth.head_model fit "$out/head-data" "$out/head-net"
python -m grip_depth.head_model verify "$out/head-data" "$out/head-net"
```

Both table views are fixed hypotheses. Each uses five frames with synthetic acquisition times 20 ms apart. The [burst reader](burst.py) requires consecutive exposures, the same calibration, a stationary indication and no large local image change. It rejects depth outliers in inverse range, requires recent support, and leaves unsupported pixels unknown. A stationary flag does not prove stationarity. Correlated bias, movement during the camera change and inaccurate rig transforms can invalidate the result.

The [second opinion](active.py) requires both head logits to be positive and an order-independent score above a cutoff fixed on tuning negatives. It checks alignment between two independently observed shafts. A grip pixel must be supported in the other registered view with matching depth. The separate surface network checks both images. The comparison evaluates each method first and applies scoring labels only afterwards. The retained baseline has its original cutoff. No live action interface consumes either model.

```sh
python -m grip_depth.head_trial "$out/edge-center" "$out/surface-net" "$out/head-net" pairs.json \
  --seed 30242000 --per-style 64 --physics --workers 4
```

The `only` comparison replaces the whole original inspection. The `recover` comparison retains the unmodified first choice and requests the new procedure on abstention. For scoring, both sets of choices are generated even when the additional views would be unnecessary. Negative proposals are counted without physics. The reported selection timer excludes rendering, camera movement, exposure, fusion and the initial registration. It is a component time.

### Full-outline registration

`--registered` substitutes a [calibrated plane search](register.py) for the initial largest-component fit in the paired path. The search evaluates a symmetric T shape at 10° intervals, then a 1° search in a local window. The supported shaft and transverse head may be disconnected. It projects back into each original view and uses measured samples only. A fitted template alone identifies neither the tool nor a clear grasp. The workflow assumes one roughly centered tool of the declared size, a level calibrated table, stationary exposures and a camera facing that plane. The three-box plant has no surrounding clutter contacts. An accepted pixel and a successful model transfer do not establish real finger clearance.

```sh
python -m unittest grip_depth.test_register
python -m grip_depth.head_trial "$out/edge-center" "$out/surface-net" "$out/head-net" independent.json \
  --registered --held --physics --seed 31174000 --per-style 100 --workers 4
```

### Inspect saved exposures

Use trusted local files only. The output reports the proposed pixel, measured depth and rejection reason. No command or transform into arm coordinates is exported. A score is uncalibrated. An acceptance is not permission to move.

```sh
python -m grip_depth.pair_review fixture "$out/example" --label pick
python -m grip_depth.pair_review inspect "$out/example" "$out/head-net" "$out/surface-net" --output "$out/inspection.json"
python -m unittest grip_depth.test_pair_review
```

Use the generated `capture.json` and `frames.npz` as the format example. A recorded example uses `source=recorded`, a distinct run identifier and calibration identifiers measured for the two stationary views. The two arrays share axes for view, capture, row and column. Each view has five 160 × 160 rectified samples. RGB is uint8 with a final channel axis. Registered axial depth is float32 in metres, with NaN for missing returns. The principal point is (79.5, 79.5) with one focal length in pixels after cropping. Rotations and translations map table coordinates into optical coordinates. The table origin must be within the small central work area. The optical Z axis points forward and image Y increases down.

Image and depth captures share one translated clock epoch in milliseconds. Each sequence is contiguous, each exposure declares an error bound and both cameras cover the same interval. Supply the actual observation time in `now_ms`. The checks cover recorded input timing. They cannot verify that the calibration was measured, that the scene was stationary between sightings or that a later result was timely. The model is trained solely on synthetic examples. Preserve independent labels and review recorded false positives separately.

The default registration reuses the image transform and cached template spectra to select promising angles. Near ties are rescored with the full spatial matcher. Use `align(raster, cached=False)` as the exhaustive reference. Both paths use only non-wrapping windows. The selector tests the shifted contacts first and only evaluates the lower-ranked unshifted contacts when needed. Check decision agreement again on every new target platform or OpenCV build.

**Adversarial shape control.** An earlier held-shape test admitted the crossbar at seed 31194077 in dim light. The model score exceeded the threshold in spite of a wide transverse bar. The paired selector now also rejects a thick end measured on either registered height patch. At a 66–90 mm offset, four of seven sampled columns must each have a continuous raised section of at least 76 mm to trigger the veto. The fixture's heel is about 48 mm wide. This condition can reject cluttered true picks. It cannot recover missing shape information. The original seed is now a regression case. Use new seeds for evaluation and keep a separate count of every incorrect and missing proposal. These geometric limits are specific to the modeled fixture.

### Solid approach obstructions

`clearance_trial` compares the paired point selector with a two-view depth screen for the gripper. The series includes empty and distant controls, near, rear, tall and two-sided blocks. Block dimensions, side, height and position vary. The renderer uses continuous projected faces at pixel centers and passes the same geometry to a separate MuJoCo evaluator. The selector sees only fused RGB-D and camera calibration. Each view has independent measurement noise. The earlier image-only stress scenes retain the original rasterization and visual clutter for regression testing.

```sh
python -m grip_depth.clearance_trial "$out/head-net" "$out/surface-net" solid.json \
  --physics --seed 38110000 --per-cell 4 --workers 2
python -m grip_depth.clearance_trial "$out/head-net" "$out/surface-net" visual.json \
  --visual --seed 38410000 --per-cell 32 --workers 2
python -m unittest grip_depth.test_barriers grip_depth.test_clearance
```

A visible center pixel can be correct when there is no room for the fingers. The sweep selector checks for occupied cells, low returns along both pad corridors and overhead interference. It can seek a different observed section when the first is obstructed. A clear approach alone does not guarantee a successful delivery. Record contacts on the pads, bridge and free load, including those at the destination. The solid trials omit unmodeled clutter, human presence and robot link collisions. The visual-only runs measure pixel selection without any contact simulation. Never use the two denominators interchangeably.

Add `--landing` to compare against an approach plus landing check. The fixed destination is assumed to be a surveyed, otherwise empty mat. The only unknown solids are the static source-table obstructions visible in the two depth crops. The planner removes the approximate starting tool footprint, filters isolated outliers, and checks a padded footprint of the handle, stem, head and gripper. It tries small offsets up to 20 mm inside the 45 mm placement tolerance. Original target error still counts after the shift. A real receiver needs new images and its own uncertainty estimate, including previously occluded regions. No continuous path guarantee is implied.

Where the receiving fixture permits arbitrary yaw, add `--turn` with `--landing` to try reorientation. Fixed-angle placements are tested first. The remaining search is bounded to ±1 radian and screens wrist angles before the full inverse-kinematics and interpolation checks. The gripper's offset from the observed handle center rotates with the item. Report the final yaw error, placement error and peak roll torque, and count loss of grip even if clearance improves. No change of orientation is attempted by default.

The optional `--effort-n 9.2` arm experiment runs a third simulation. It compares the same chosen point, landing and turn with fixed jaw closure versus a symmetric feedback adjustment. The `controllers` section counts only matched attempts. Its placement error uses completed attempts. Peak jaw effort is the maximum absolute simulated slide actuator force per jaw, including transients. Neither a contact force measurement nor a rating of the real gripper follows from these parameters.

```sh
python -m grip_depth.clearance_trial "$out/head-net" "$out/surface-net" paired-solid.json \
  --physics --landing --turn --effort-n 9.2 --seed 41350000 --per-cell 20 --workers 2
```

### Replay one whole two-camera transfer

```sh
python -m grip_depth.transfer_review record "$out/turn" "$out/head-net" "$out/surface-net"
python -m grip_depth.transfer_review verify "$out/turn" "$out/head-net" "$out/surface-net"
python -m grip_depth.transfer_review record "$out/pinched" "$out/head-net" "$out/surface-net" \
  --case pinch --label pick --seed 900 --style clear
```

The trial stores the raw exposure arrays and camera record separately from the scenario recipe. The observer processes the saved capture and model bundles. It checks the finger corridors, then considers landing and wrist angle. Only after that decision does the scorer evaluate the selected pixel, attach solid geometry to the physics fixture and score the free load. The inspection uses the transfer ledger, jaw feedback and post-hold samples. A target rejection, a false selection, a model slip and a missing placement witness all have different outcomes.

`verify` re-creates the recorded fixture and compares every file, including motion and action feedback, byte for byte. Repeat it in the same pinned numerical environment. It does not rewrite a receipt. A replay match can reproduce a failure. Check `score.verified` separately. For a second codec check, run `python -m rover_replay inspect-pickup TRANSFER/transfer.json --native` from the installed ROS environment. The ROS process only needs the saved transfer. Place any new report outside the sealed recording directory.

For existing camera recordings use `grip_depth.pair_review inspect --swept` to inspect a point. The full transfer fixture only supports generated scenes. None of these commands control anything.
