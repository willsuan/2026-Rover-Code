# Can stationary depth evidence break a shared reference ambiguity?

The [servo comparison](../servo_witness/PROTOCOL.md) includes a deliberately correlated failure. Every printed mark shifts together, the measured yaw is biased, and the held request log and measured yaw have the same bias. The reference observations can agree on the wrong camera correction. A real movement of both simulated lenses can produce the same ideal projections of the marks. We ask whether the rover's **existing depth images** independently distinguish these two cases.

## What the observer may see

Retain the original two synchronized, nine-frame depth records used before pickup. Compare them with the last five frames from each receiving camera. Give the observer the reported intrinsics and extrinsics and the planar correction already obtained from the independent reference reviewer. Do not give it scene labels, simulator shapes, marker identities, object or obstacle masks, applied perturbation, endpoint, control labels, measured or requested angles, tool class, style, noise seed, or success. The static comparison cannot change a correction or issue a command.

Use the same table coordinate system for both sets of images. Elevated points in a preregistered source region are candidates for unchanged landmarks. Exclude the receiving end of the bench, where the hand and tool are expected after transfer. No premise says the source region stayed fixed. Some trials have no obstacle. A slim or low object can be indistinguishable from missing or noisy depth. The original pick image includes the tool and may occlude other surfaces. Report these limitations separately.

## Fit before the held comparison

Use disjoint requests with these first seeds. Preserve the scene type and camera-style rotation from [the arm trial](../arm_futures/trial.py) and the level table, frozen placement policy, randomized physical release, scalar intersections, surveyed witness layout and final telemetry review from the servo study.

| Purpose | Starts | First seed |
| --- | ---: | ---: |
| Fit on matched scenes | 224 | 1298100000 |
| Develop on matched scenes | 96 | 1298101000 |
| Test on matched scenes | 192 | 1298102000 |
| Test on shifted appearance | 128 | 1298103000 |
| Test on non-target tools | 72 | 1298104000 |

Use separate software pilots at 1298120000 with the same 1,000-seed spacing. Pilot counts in order are 32, 16, 16, 16 and 12. A held start is never a fitting example. Generate a single physical transfer for each eligible request. Keep failures, refusals and tests with no useful static feature in the denominator.

During fitting and development, render a stationary camera and a changed camera on the same post-release scene. Use symmetric yaw perturbations about the base spanning 0.005 through 0.020 radians. The preferred transformation for training is the known camera correction. No grip, contact or placement outcome supervises the ranker. Fit a small regularized pairwise model with no intercept on **differences** in depth agreement. Swapping candidate order must reverse its score. Compare against a direct geometric agreement baseline with identical candidate transformations, measurements and eligibility rules. Use development evidence to choose thresholds. Seal the geometry, model, thresholds and paired comparison software before generating test requests.

## Paired readings

Use the same simulated post-release camera and telemetry challenges as the servo study. The large yaw change is 0.015 rad and the small change is 0.005 rad. Use a common, unaltered acquisition model except for the named intervention.

| Reading | What changes |
| --- | --- |
| Nominal | Nothing |
| Moved | Actual camera pair rotates about the base while reported poses stay fixed |
| Coupled | All marks rotate by the inverse yaw, encoder readings shift, and the requested-angle log is intact |
| Common | Coupled plus the matching error in the request log |
| Small common | Common with the smaller yaw |
| Missing history | Remove the pre-pickup depth history only at the reviewer on nominal, moved and common observations |
| Moving landmark | In two additional sensing counterfactuals, relocate the obstacle about the base after the transfer. Rotate it with the lenses on moved and with the marks on common. Keep the other surfaces, motion, outcome and logged angles fixed. Re-render depth and auxiliary images |

The altered obstacle is a sensing intervention after the recorded motion. Do not simulate a second pickup, claim that the obstacle actually moved, or permit the resulting reading to alter a physical outcome. Check the displaced silhouette independently in the pilot. Compare empty and nonempty backgrounds separately. Hidden geometric labels may enter these analyses only after the decisions have been sealed.

## Decisions and accounting

The optical baseline already requires independent marks, table observations, measured gripper consistency, a synchronized held-request check and a bounded placement estimate. Show the independent reference result before the request check as a diagnostic. The new decisions can only withdraw the held-request result.

* Apply the static comparison when an admitted correction exceeds 1 mm of maximum displacement on the surveyed 250 mm disk. Smaller changes pass through. Report how many frames enter the comparison.
* A **mismatch veto** withdraws a correction only when depth evidence prefers identity by the fitted margin. Missing or ambiguous evidence leaves the prior decision unchanged.
* A **strict check** requires positive depth evidence for that correction. Missing or ambiguous evidence withholds the result.

The primary contrast is the learned mismatch veto against the held-request reviewer on Common for matched starts. Report false confirmations, true confirmations, unconfirmed physical hits, accepted registrations more than 1 mm in error, withdrawals, added false holds on originally accurate frames and lost true confirmations. Show shifted appearance and the other interventions separately. A withheld reading from poor visibility is an availability cost. Count all mechanical outcomes, stops, losses, refusals and wrong tools. Use 4,000 paired whole-request bootstrap resamples for reported percentage-point effects.

Time the extra review separately from simulation on a single CPU thread. Preserve replayable camera evidence for a successful rejection if one occurs, a genuine shift, an unresolved case and a misleading landmark. The test is synthetic and provides neither a sensor guarantee nor motion authorization.
