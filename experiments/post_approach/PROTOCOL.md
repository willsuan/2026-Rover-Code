# Arriving at a post from an uncertain coordinate

Can an early stereo sighting and a choice of final heading increase the number of confirmed stops without relaxing a distance or motion check? Run a disconnected simulation, with simulated stereo and noisy feedback. No live post, surveyed CU mount or physical rover is involved.

The task changes from [holding a requested pose](../corridor_study/PROTOCOL.md) to **reaching an acceptable region**. These outcomes cannot be compared as the same benchmark. The primary comparison here is `region` versus `map_region` under the combined challenge. Keep the models, mechanics, scene, physics rate, measured history and tracking search fixed. Include every simulated request. The unit of replication is the generated course.

## What counts

The 2027 [autonomy rules](https://drive.google.com/file/d/1rsKkkrWkLyB8JmJG5VgD8T7EQ4WewH5A/view) and [organizer Q&A, question 29](https://urc.marssociety.org/home/requirements-guidelines/qa) motivate the 1 m limit measured from the closest part of the rover. This fixture models a vertical post **axis** and horizontal distance. The extra 0.40 m clearance, 50 mm localization test and motion margins are internal design choices. They are not competition requirements.

A successful request must meet all of these criteria.

* The preflight planner accepts a route. The simulated drive reaches the end with no hold. The fixture includes the inherited idealized contact and tilt interlock.
* No contact between a non-tire moving solid and the terrain has normal force over 1 N at any 2 ms integration step or additional 20 ms endpoint. Tire contact alone does not trigger this criterion.
* Every sampled configuration is at least 0.40 m from the post. The final configuration is within 1.00 m. Reconstruct all mobile solids from 411 observations spaced 20 ms apart. Use the lower limit of [the distance interval](physical.py) for the minimum, and the upper limit for the final test. No interpolation claim applies between samples. There is no physical post collider.
* Translational speed stays at or below 0.025 m/s and absolute yaw rate at or below 0.04 rad/s over the ten final measured simulator endpoints. The simulation uses 7.2 s of tracking and one second of zero demand. The interlock overrides all remaining requests after a hold.
* The independent terminal check indicates arrival, and the reported location is within 50 mm of the intended post. Count every indication that fails any preceding requirement separately, including prior terrain strikes that the terminal camera cannot see.

The operational check uses only recorded sensor evidence and the held state. Physical scoring runs after the drive. The original pose error supplied by `Run.summary` is only a diagnostic. A held request remains a failure even when parked in a plausible location.

## Observations

Draw a nominal coordinate 1.29 m forward of the old endpoint. Add independent zero-mean map errors with 0.067 m standard deviation on each horizontal axis. Draw post height uniformly from 0.50 to 1.50 m, a random yaw and an ID from 0 through 49. The coordinate error, actual post, simulated mechanism state and obstacle coordinates stay out of the policy. The terrain mapper receives its original five depth observations. Motion tracking uses a learned response model and noisy pose, encoder and yaw-rate history. Simulated absolute pose sensing remains an important assumption.

At each stop, collect 11 motion receipts at 20 ms intervals. Check zero requests, each measured wheel rate at most 0.25 rad/s, absolute gyro rate at most 0.045 rad/s, position drift at most 25 mm and heading drift at most 0.020 rad. Reject gaps, mixed sessions, duplicate pixel pairs, unexpected sequences, stale observations and unregistered camera or gravity samples. Check the camera record against a separately saved pixel and metadata digest. A consistent error in both the source and its record is still possible. The last three exposures are spaced by 60 ms. The latency assumptions are 12 ms to receipt and 26 ms to evaluation. This compares snapshots on a stopped simulation clock. It does not demonstrate real processing time or account for motion during planning.

At departure use the calibrated high-density crop from [the camera comparison](CAMERA.md), after two seconds at zero. Level the images with noisy gravity. Require three checked geometric fits, depth between 3.2 and 5 m, agreement within 75 mm horizontally and 70 mm vertically, and each estimate within 0.36 m of the nominal coordinate. The median XY estimate may guide one route. Its time-limited receipt cannot count as an arrival. A failed required survey declines the drive.

At the end use new independent wide images and gravity readings from the simulated final poses. Check the expected ID on all three, the same 0.36 m map agreement, within 95 mm of the frozen departure estimate if used, and a bearing within 0.50 rad. Use the fitted rigid prism, edge and second-square screens with the existing three-frame lock. The projected uncertainty includes fixture floors on range, extrinsics and motion. Errors can be correlated across frames.

### Distance witnesses

For a known attitude and exact observation, a containing solid gives a lower bound on nearest distance. The hull and permitted payload fit within 0.62 m of the chassis origin. A 0.71 m ball at each rocker pivot covers that side of the suspension including a tire for all joint angles in the placeholder model. Orthogonal projection cannot increase these radii. For an upper bound use a real point inside the hull near the front face. Project its lateral segment to the horizontal plane and minimize distance along the segment. Pad both bounds at each exposure by three projected standard deviations plus 6 mm. Require every interval to lie inside [0.40, 1.00] m. This is conservative geometry conditional on pose, optics and dimensions. The padding is a heuristic under sensor error. A real arm, mast, cables and protrusions require new geometry.

## Fixed comparisons

| Arm | Anchor | Axial aim | Alternative heading |
| --- | --- | ---: | --- |
| fixed | Unmodified requested endpoint | 1.29 m from nominal | No |
| mapped | Nominal coordinate | 1.22 m | No |
| map_region | Nominal coordinate | 1.22 m | If axial route refused |
| sighted | Measured coordinate | 1.22 m | No |
| region | Measured coordinate | 1.22 m | If axial route refused |
| reserve | Measured coordinate | 1.22 m | Also check routes with less than 0.11 m estimated terrain clearance |

All six policies can already detour laterally. Keep the contour network, hybrid motion predictor, detour settings and adaptive controller from the fixed study. Axial routes use the existing route generator with the adjusted endpoint. Recompute the reference and retain the zero-demand interval. The extra search enumerates 11 heading offsets, three distances, and three lateral controls with nine choices each. Prune with short path samples, screen all survivors at 97 stations and refine two half-step levels. Enforce the same wheel budget and terrain evidence as the fixed study, plus a predicted 0.51 m clearance to the post using an expanded rectangle for the new routes. Require more than 15 mm extra terrain clearance to displace an already accepted axial route.

On `fixed` and `region` repeat terminal inspection on the **same** physical drive with three single changes. Substitute the original rectangular distance check, the original prism fit, or the narrow forward mount. Record successes, wrong indications and refusals for each. Keep failed drives in the denominator. None of these diagnostics can rescue the primary outcome.

## Evaluation

Use seed 849821 after development on 161309 and an archive pilot on 744629. Evaluate 256 ordinary courses, 256 with higher obstacles, 320 with higher obstacles, lower grip, greater lag and degraded terrain optics together, and 256 offset stress cases. Offset stress keeps the combined mechanics and increases map error to 0.195 m per axis and doubles marker disparity noise, missing probability, blur and bias scale. Matched course indices share underlying draws across conditions. Never pool them as independent.

Report success, indications without complete success, wrong location, holds, terrain strikes, actual distance violations, measured refusals and a breakdown by stopping reason. Compare `region` with every other arm. Resample matched indices with replacement 4,000 times, seed 2731, within each condition. Use percentile 95% intervals on differences in all-request success, incorrect indications and strikes. The rest of the contrasts are descriptive. Report controller regressions under stress.

Use the [corridor study environment](../corridor_study/README.md) and put `experiments`, `ros2_ws/src/rover_replay` and `ros2_ws/src/perception` on `PYTHONPATH`. The native extensions must match the pinned source. Use one BLAS thread.

```sh
python -m post_approach.archive "$PRIOR" "$WHEELS" "$RESPONSE" "$SURFACES" run/posts test higher combined offset
python -m post_approach.archive "$PRIOR" "$WHEELS" "$RESPONSE" "$SURFACES" run/posts test higher combined offset --verify
python -m post_approach.score run/posts run/posts-results.json
python -m post_approach.score run/posts run/posts-results.json --verify
```

Outcomes, mechanical traces, pixel receipts and full prediction fingerprints are sealed in small resumable blocks. A full verification re-simulates every drive and regenerates the images. It compares numeric archives and summaries byte for byte. Retain the exact package versions printed in the recipe.
