# Can another contact survive the final checks?

In the earlier continuous release study, the measured grip was withheld for leverage on 37 of 192 matched starts and 35 of 192 appearance-shifted starts. Ten further matched requests stopped at the paired color check. The gripper may have been able to take a different contact on the same shaft. Those starts motivate this follow-up and contribute no evidence to it.

## Keep the previous decisions

Start with the [camera-only projected reader](../arm_direct/). Keep every grip it accepted and its exact release. Keep all identity, camera, motion, approach, placement and unsupported-evidence refusals. Only reconsider **leverage** or **paired color veto** when an otherwise complete observed grip was withheld. No arm has moved. The reconsideration uses the original five or nine images from each eye. It gets no extra exposure, camera motion, post-pick feedback or physical outcome.

A nine-frame source must still satisfy the [disjoint motion and registration checks](../active_grasp/PROTOCOL.md). Each replacement must use a new measured contact, verify its depth locally in both calibrated views, pass both contact patch checks, the original raw sweep, bridge, coverage, height and appearance checks, and an independent first-window obstacle check on nine-frame starts. Require the [paired pad evidence](../active_grasp/CONFIRMATION.md) even when the original grip used only five frames. The five-frame application is a deliberate extrapolation from a nine-frame threshold. A previously vetoed point cannot supply a motion. Also exclude other returns within 3 mm of that measured position to avoid counting the same location from the other camera.

Test the two observed centers and offsets of 10 through 32 mm in 1 mm steps on each side in both images. The earlier grid used 2 mm spacing in this range. Keep one instance of each reacquired measurement. Require both a direct and learned [handle-end estimate](../active_grasp/PRECISION.md), overlapping intervals, at least −24 mm of leverage at both worst-case ends, and a final measured-footprint check across the observed center and two bounds. Use the existing camera-only release model and chosen marker on every surviving grip. Each replacement has to pass these checks independently.

## Compare the choices

- **Original** returns the exact earlier camera-only result.
- **First** tries admitted replacements in order of absolute measured displacement from the original +24 mm headward preference, breaking ties with contact patch evidence and then view order.
- **Ranked** counts the surviving raw and paired approach checks when the candidate's gripper center moves ±2 mm along each of the two local axes or the gripper angle changes by ±0.03 rad. These six perturbations measure sensitivity only. They cannot create a candidate or alter the command. Maximize that count, prefer a smaller predicted terminal distance plus calibrated radius, then use the first method's tie-breaks.
- **Robust** keeps a replacement only if every one of the six perturbations passed. No added refusal can change an earlier accepted command.
- **Strict** also requires predicted distance plus radius at most 5 mm for the replacement. This accuracy preference is independent of physical verification.

All measures include every hold. The primary comparison is robust versus original on verified placements within 5 mm across all matched starts. Compare precision to the unperturbed first choice, the ranked alternatives and the additional strict condition. Count any contacts, losses, incorrect objects, mechanical refusals and other failures separately. Show absolute errors on verified transfers, reason-specific gains, attempted replacements and physical incidents. If more attempts produce more contacts or grip loss, the result demonstrates a tradeoff. Perturbation success never establishes safety.

## New held arms and synthetic sensor stress

Use one independent continuous marker per start, uniform in area within a 12 mm disk around the nominal receiving center. Use the earlier [arm scene distributions](../arm_futures/PROTOCOL.md) with fresh seeds starting at 1289100000 for 192 matched starts, 1289101000 for 192 shifted appearances and 1289102000 for 72 non-targets. Add 144 high-dropout small-block starts beginning at 1289103000. Run that final group with original images and separately with the [fixed color interference](../active_grasp/FAULTS.md). Each condition begins before any reader has inspected the images. Keep the same marker, depth and mechanics for the two conditions. Report them separately. Twelve-case software pilots begin at 1289120000 with the same spacing.

Require all selectors to finish before the simulation and visible-contact labels become available. Run each distinct selected grip and release command with the same scene and material properties. Use the existing independent physical witness. Never simulate a non-target command. Count each start once per method regardless of how many candidates it considered. Compute 95% percentile intervals from 4,000 paired whole-start resamples. Retain the original and candidate commands, per-candidate diagnostics and incident changes. Reproduce an illustrative recovery, an unrecoverable hold and a failed replacement if available. Time the original and recovery paths on identical decoded arrays after warmup on one host thread. Include declined starts. Exclude file access, model loading, acquisition and the independent simulator.

This is a stationary virtual bench. Timing, clearance and recovery rates cannot be transferred to hardware without measured cameras, gripper dynamics and independent custody checks.
