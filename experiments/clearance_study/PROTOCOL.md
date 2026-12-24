# How much information does suspension feedback add to a stop check?

A [previous study](../post_approach/RESULTS.md) found 85 physically qualifying map-guided stops in the combined condition that lacked confirmation. Its distance bracket used containing balls at the rocker pivots and one segment through the front hull. The bearing and distance can sometimes be certified more precisely without changing sensors. Extra joint feedback might tighten the opposite end of the bracket.

**Keep the old drive, measured evidence and score.** This is a post hoc diagnostic on the original 1,088 scenarios. It cannot predict performance on new terrain. Reconstruct the original terminal evidence from each saved mechanical state. Require its fingerprints, camera selection, held state, request, image decision and measured score to match the original. Analyze the simple fixed endpoint, map region and sighted region policies separately.

## Comparisons

1. Recover the original pivot and hull calculation.
2. Compute a new projected support bound using the known axes, lengths, tire cylinder and permitted load envelope. All joint angles are unknown. The upper witness must be a real point inside the hull. This is the primary change with existing sensors.
3. As an information study, simulate simultaneous absolute angle readings at the left and right rocker and bogie. Add per-channel uniform errors bounded by 0.025 radians. Repeat with 0.10 radians. Use only their observed values and declared bounds for the new calculation. No such sensor has been validated on the vehicle.
4. Inject a common unreported angle offset into one artificial source while keeping its claimed tolerance. Examine failures of conditional bounds. The original camera, movement, receipt and association checks stay unchanged.

The lower and upper distance test remains 0.40–1.00 m. Preserve each observation's full error allowance of three projected standard deviations plus 6 mm and the worst bounds across all three. A held drive, rejected frame or inconsistent target remains unqualified. Do not use a later position, physics truth or past impact to improve a terminal measurement. Check each output against a separate physical measurement reconstructed by [the scorer](../post_approach/physical.py). Count each lost and gained valid confirmation, all incorrect indications including earlier terrain contact, and indications which fail the proximity test. The primary contrast is projected bounds versus the original on map region combined. Compare matched whole requests using 4,000 bootstrap draws, seed 2731. Repeated policies and conditions share draws. The extra sensor and offset runs are sensitivity checks.

Independently test the geometry under a broad range of arbitrary joint angles and tilts, near both cutoffs. Compare conditional distance bounds with multiple independent physical projections of the actual simulated solids. Report any violation. Treat the horizontal transformation, post location, dimensions and declared angle errors as exact for this geometry test. Camera uncertainty in the separate image exercise is empirical. Neither exercise verifies physical clearances.
