# Can a stationary tool look as though it moved?

The [previous color and range search](../near_surface/SITES.md) completed 49 of 120 simulated small-block transfers under high dropout. Replaying those captures revealed 39 refusals for instability. A preferred contact pixel can jump 26 mm along a stationary shaft between two windows. We want to establish whether the *whole observed shape* stayed put while still detecting a change in calibration or depth.

These are decisions for a stationary virtual bench. No branch has an arm endpoint. The instrumented release, object labels, cameras' true fault state and hidden obstacles are available only in fixture construction and scoring.

## Development findings that changed the design

The old evaluation scenes now count as development data. A first version used learned depth estimates for both the motion check and for rechecking an apparently blocked approach. It completed 95 of those 120 transfers. A fixed joint filter completed 96. **Both struck the same small block** on scene 93658213. The simulated left pad hit it at 1,722 ms. All five extra lost grips on an initial 240-case sweep occurred at rearward offsets. A successful-looking transfer count can hide either failure.

The primary treatment therefore keeps the existing measured approach veto intact and uses only central or headward grips on retries. We keep the more permissive alternatives to expose the tradeoff. We also probe shorter angular disturbances after observing strong rejection of larger yaw steps in development. The extra exposures come from the same recorded burst. There is no new camera or pose change request.

## Frozen fit and calibration

1. Work in inverse range, using the calibrated table to put disparity differences on a common metric scale. For optical depth `z`, floor depth `f` and optical center height `a`, calculate `r = a (f/z − 1)`. Height is `r / (1 + r/a)`. Reject unsupported rays. Preserve the unmodified input to all contact and identity checks.
2. Predict a convex mixture of the measured ray, local 3 × 3 and 7 × 7 averages, and two 3 × 3 filters weighted by color alone and by color with range. The 16-input, 20-hidden-unit network has 445 fitted numbers. Train on 288 scenes, both cameras, five, four and nine exposure windows, drawing 640 rays per window with half sampled near structure. Fit against a *different* eight noisy observations of the same rays. The label, grip mask and true depth never supervise the weights. Select the lowest development error over 16 epochs on a further 48 scenes. Keep all original head, contact, height and small-obstacle readers fixed.
3. For the motion score, use the disjoint first five and last four exposures. Map heights from 10 to 24 mm linearly into occupancy [0, 1], clipping outside. On the intersection of directly supported rays compute the sum of squared occupancy differences divided by the sum of both squared occupancies. Require 45% overlap, 240 joint foreground rays and at most 20% mean occupancy in each image. A failed check returns score 1. The larger of the two camera scores controls the veto.
4. Set the limit separately per method at the 237th smallest score from 240 separate stationary high-dropout scenes. This is a nominal 2% upper tail for this simulated mixture. It does not bound performance under changed optics, occlusion or motion.
5. Reserve seeds starting at 1280000000 for fitting, 1280001000 for development, 1280002000 for range evaluation and 1280003000 for calibration. The [weight catalog](models/index.json) binds the previous readers, the learned kernel and the limits. Weight, feature code and calibration identities must agree. No threshold or model selection uses the new transfer records.

## Paired mechanical comparison

Begin with the [earlier color search](../near_surface/sites.py). Every method sees the same five or nine frames per camera. Validate the full timestamps and sensor contracts, but compute every five-frame decision from its own prefix. A revisit still requires the original first decision of insufficient clearance and at least 16% missing depth. Keep the old decision exactly for five-frame cases. For a nine-frame case hold on measured disagreement. Preserve each existing proposal otherwise.

Search only when the older adaptive result reported instability or insufficient clearance. Require the original identifier, cross-camera geometry and a valid paired contact. Retain the earlier per-camera angular and transverse limits of 0.08 radians and 5 mm. Allow a slide up to 50 mm within the observed handle when the disjoint shape evidence agrees. Try the existing measured axial candidates in order of proximity to the 24 mm headward preference, breaking ties toward the head. Require all 16 approach bins, bridge clearance and the initial high-return cluster check. Repeat the measured height veto and the existing color and depth exclusions at pickup and placement. Use the actual contact pixel, bilateral patch support and reciprocal depth. Keep the same nominal pad height, effort, release envelope and transfer witness.

| Method | Disjoint motion evidence | Clearance on retry | Allowed retry sites |
| --- | --- | --- | --- |
| `baseline` | Earlier preferred-point check | Original search only | Original search only |
| `witness` | Per-ray temporal mean | Original raw sweep | Both directions |
| `stationary` | Learned mixture | Original raw sweep | Both directions |
| `guided` | Fixed color and range filter | Original raw sweep | Center and headward |
| **`guarded`** | **Learned mixture** | **Original raw sweep** | **Center and headward** |
| `point`, `local`, `joint`, `learned` | Per-ray, 3 × 3, fixed joint or learned, respectively | May recheck scattered high returns using the same estimate | Both directions |

The last four are diagnostic ablations. They require raw coverage and bridge checks and reject a cluster of at least four nearby elevated returns before reconsidering any blocked sweep. All methods retain the raw landing and prior obstacles. No view is interpreted as proof of a safe real motion.

### Independent groups

The [generator](archive.py) starts at 1280030000, advancing by 1000 per successive row of the table. The 12-per-part pilot uses separate seeds starting at 1280020000 and is excluded from the estimates.

| Part | Scenes | Purpose |
| --- | ---: | --- |
| `small0` | 180 | High dropout, one small block |
| `small1` | 180 | Same distribution with different physical seeds |
| `stress` | 240 | Equal counts of thin and low obstacles under high dropout |
| `solid` | 216 | Six layouts under high dropout, including a two-sided pinch and empty control |
| `mixed` | 288 | Six appearances, each with 24 small, 12 thin or low, and 12 solid-layout scenes |
| `negative` | 432 | Twelve wrong-object categories across six appearances and six layouts |

Primary endpoint is guarded minus baseline verified delivery on **all 360 small-block scenes**, including every hold. A success requires a visible strip at the selected pixel, completed free-load physics, no flagged unintended contact and independent verification of the release. Tabulate every new or prevented contact, loss of grip, mechanical abstention and wrong-tool proposal. Never move a wrong object. Compare guided and guarded separately to isolate any incremental value of the learned motion check. Use 4,000 paired whole-scene resamples for 95% percentile intervals. Show absolute counts even when no adverse event is observed. Never infer zero risk from a finite test.

## Separate sensor and timing tests

- Evaluate the independent noisy range target on 144 new scenes from the same generator as the fit. Use the same measured rays for all estimates and average squared residuals by scene. Report errors in the metric disparity coordinate. Future noisy targets contain measurement error.
- On 192 new high-dropout scenes beginning at 1280004000, use the same timestamps, calibration record, RGB and initial depths. Re-render only the final four depth exposures with camera azimuth disturbed by 0.25°, 0.5°, 1° or 3°. Alternate signs. Include an unchanged control and a single-camera disturbance. This intentionally decouples RGB from depth. Evaluate the gate on every scene, including ones where a complete reader could have stopped after five frames. The primary diagnostic contrast is learned minus fixed joint rejection at 0.25° with both cameras affected. As additional sensor controls, compare the remaining two constituent kernels (wide average and fixed color) and a single global convex mixture fit on the same training residuals. Use the same stationary calibration order for each. Report matched false holds as well as detection.
- Time single-process CPU review starting with decoded arrays and loaded models. Compare the original reference implementation, the single-branch execution of the same policy and guarded review. Exclude rendering, simulation and training. Report camera windows separately. These host timings do not establish a rover deadline.
