# Can independent servo telemetry expose a correlated reference fault?

A shared yaw bias can defeat a plate, two separate marks and a gripper silhouette together. The [first reference study](../release_reference/RESULTS.md) observed false confirmations when the marks rotated about the base and the measured turret angle shifted. A [geometry-selected pair](../witness_layout/layout.json) improves expected visibility. Additional visible evidence could admit more bad estimates during this same fault.

This follow-up tests a **veto** from the logged request at the final stationary hold. A requested angle is never used for forward kinematics, image registration, pose estimation, uncertainty or motion. Only the independently measured joint vector can supply those checks. The new diagnostic cannot confirm a previously withheld observation.

## Freeze the comparisons before generating new requests

Use 144 matched, 96 appearance-shifted and 72 non-target requests with first seeds 1297100000, 1297101000 and 1297102000. Use a software pilot of 12 each at 1297120000 with the same spacing. Keep the [paired placement study](../witness_layout/PROTOCOL.md) planner, pose limits, relocated physical survey, scalar rays, contact checks, random post-release impulse and complete physical denominator. Generate one motion per request. No challenge may resume a stopped trial or alter the trajectory, command, release physics or target.

Capture the requested yaw before each physics step. A completed hold can supply its final request only while the existing controller retains it unchanged across the receiving observation. Export a held interval bounded by that observation. Capture five simulated encoder readings with the five receiving depth stamps. Keep the original measurement model and the original last sample. For noisy controls raise independent yaw noise from 0.0007 to 0.002 rad, keeping other coordinates fixed. Simulated timestamps and packet arrivals are separate. No external communications occur.

## Two ways to obtain the same projected mark locations

Let the displacement be a rotation Δ of 0.015 rad about the arm base. Keep all reported camera transforms unchanged. First generate both depth and auxiliary views afresh from lenses physically displaced by Δ on the frozen state. This is a different observation of the same physical release. The plate and both independent witnesses remain fixed. A geometric correction by Δ is appropriate.

Next keep the actual and reported cameras fixed, rotate the plate and both witnesses by −Δ about the base, and add Δ to the turret encoder. A geometric correction by Δ now corrupts the registration. Check by projection that all ideal marker corners in these two experiments coincide before foreground occlusion, blur and noise. Render solids from the appropriate lens each time. Report nominal and displaced observations separately. Neither the movement label nor simulator body coordinates may enter the reviewer.

## Reviewers

The common **Independent** baseline requires the original surveyed plate fit, both witnesses in both eyes, observed depth plane, registration quality, measured gripper consistency, slide evidence and optical interval. All additional reviewers use that exact answer if admitted. Reported commands may be checked only against measured yaw. Use an independently surveyed arm and the measured joint vector to get the horizontal radius ρ of the bridge about the base. Express a yaw discrepancy d in equivalent millimetres as 2ρ |sin(d/2)|.

| Reviewer | Additional requirement |
| --- | --- |
| Terminal | Latest discrepancy no more than 3.5 mm, the existing gripper consistency tolerance |
| Tight | Latest discrepancy no more than 1.5 mm, the existing independent mark tolerance |
| History | Terminal plus at least three distinct synchronized healthy samples of five within 1.5 mm |
| Immediate history | Same as History with no waiting for final packets |

Require a valid epoch, sequence, acquisition timing and measurement provenance. Reject failed or missing final feedback. A previous angle cannot stand in for the final sample. Earlier service failures can remove votes. The bounded reviewers may wait at most 80 ms after the last depth exposure for their synchronized records. Report the extra waiting time separately from CPU work. Never retime a delayed sample or treat its arrival as its acquisition time.

## Paired challenges

Use no displacement on nominal, isolated command, timing and missing-data checks. These are synthetic interventions with no claim about their hardware frequencies.

| Name | Changed evidence |
| --- | --- |
| Nominal | Unmodified capture, logged request and measurements |
| Moved | Both true camera poses rotate by Δ |
| Coupled | All marks rotate by −Δ and every measured yaw increases by Δ |
| Common | Coupled plus the same Δ in the reported request history |
| Small | Coupled at 0.005 rad |
| Late step | Coupled with the measured yaw offset only on the final sample |
| Request | Only the recorded request increases by Δ |
| Noisy | Higher independent yaw noise |
| Noisy small | Higher noise with the small coupled fault |
| Glitch | One earlier measured yaw increases by Δ |
| Missing or failed | Missing final feedback, failed final status, missing request or only the final feedback available, reported separately |
| Delayed | All joint packets arrive 40 or 120 ms after acquisition |
| Skew | The final measurement is reported 20 ms off the depth stamp |

The shifted command in Common and Request is a fault in the diagnostic log only. A biased reference shared by both logs can be undetectable. No actual alternate motion or compensation is attempted. Keep the controller and physical outcome fixed.

## Outcomes

Primary contrast is **History minus Independent on Coupled**, across all matched starts. Report true and false confirmations, unconfirmed hits, accepted frames with more than 1 mm maximum registration error over the surveyed disk, withheld cases and their reasons. An added false hold counts an originally accepted frame with accurate registration that the gate withholds. Also count the loss of true confirmations separately. Show the same costs on Nominal, Moved and every adverse control, including missing telemetry. A withheld response to missing evidence is an availability cost and can be operationally necessary.

Use 4,000 paired whole-start bootstrap resamples. Report shifted imagery separately. Report all planner holds, wrong tools, mechanical failures, contact and loss counts. Time the veto after decoding and the combined independent decision on fixed observations. Keep misleading and useful examples for replay. Even an apparently perfect simulated veto cannot validate a real servo, trusted actuator log, synchronized cameras or hardware timing.
