# Conditional study of wider sensor coverage

The original synthetic cameras cannot see the edge of the support under the [tested rotations](../static_witness/FIELD.md). A visible perimeter would offer a different reference from an obstacle or printed plate. We test this possibility under an explicit sensor requirement. Either the native sensor has an unused outer image at the same focal length and pixel pitch, or an added sensing capability would be required. Resampling the existing image cannot supply these measurements.

This design is registered before the [static-depth comparison](../static_witness/PROTOCOL.md) generates its test records. Run this extension after that study finishes. Reuse all its locked decisions and physical starting requests, including pre-motion holds and non-target tools. The 192 matched, 128 shifted appearance and 72 negative requests are **the same starts**, with extra hypothetical measurements. They must never be added to the original counts as separate trials. Use only its disjoint pilot for software development.

## Separate measured and hypothetical inputs

* Keep the original 160 × 160 depth, auxiliary images, registered marker positions, joint readings, command checks and candidate camera corrections unchanged. No virtual motion of the arm or lenses can be requested.
* Add a separate synthetic stream of outer depth pixels at the two fixed poses. Test centered square widths 192, 208, 224 and 256 pixels, with the same angular samples where fields overlap. Retain 160 as the unextended control. Only the outer samples are new. The central image must never be regenerated as an extended-camera control.
* Reconstruct the exact original physical release from its frozen request. Check the resulting transfer, witness and physical follow-up against the sealed observations before using the terminal snapshots. Use the same five final exposure times and single-ray intersection check. Correct camera poses and geometry are available only to the evaluator.
* Add synthetic disparity noise, frame bias and missing depth. Preserve common noise across widths. A measured surface close to the expected tabletop can contribute positive support. A missing value is unknown. No absence of range can certify open space or exclude a support.
* Calibrate the edge references once from separate synthetic depth measurements of the empty fixture. The reviewer may use the reported camera calibration, a known support plane, approximately axis-aligned rectangular sides, and measured support limits. It must receive no true dimensions, ray labels, hidden movement, manipulation outcome, obstacle identity or true mark locations.

## Proposed test

Infer support limits from positive tabletop returns with broad tangential coverage inside the image border. Limit runtime measurement to a sparse band around well-supported limits, excluding the original crop. Save the selected ray identities. Evaluate the same points under the reported pose and the already proposed correction. Use the source ray's plane intersection for horizontal position, with noisy range only to qualify a plausible support return.

A point demonstrably beyond a surveyed limit contradicts a candidate. A point just inside a limit provides positive agreement. Group nearby rays along each measured edge. A cluster may share a depth error. Count each conflicting spatial group once. An incomplete calibration can leave a motion unobservable.

For a previously accepted change beyond 1 mm on the 250 mm survey disk, compare four decisions.

1. Keep the existing held-request observation without peripheral evidence.
2. Withdraw on a single contradictory measured point.
3. Withdraw only on a spatially supported contradiction.
4. Require positive edge agreement for the proposed correction and contradictory support under identity.

Also compare the existing static geometric and learned decisions. Show a combination that rejects either supported contradiction, and a stricter combination requiring at least one positive vote. These tests are vetoes only. They cannot correct a measurement or recover an earlier refusal. Freeze all numerical limits on calibration and pilot evidence before scoring any extended test observation.

## Controls and outcomes

The primary contrast is the 224-pixel grouped veto against the held-request observer on the common marker, encoder and request error for the matched group. Report the other widths separately. Include actual lens displacement, nominal sensing, the smaller common error and the distinct moving-landmark challenge. Keep one missing peripheral eye and both missing as controls. Stress a one-pixel indexing error on the added stream. The original central observations stay unchanged.

An edge can fail as an independent witness. In two sensing-only counterfactuals, rotate the perimeter with the moved lenses or with the shifted markers. Do not change the physical destination, motion or central support. Check the original field still sees the interior top surface throughout. These comparisons represent a correlated fault in the perimeter reference. They do not simulate physically moving a table under a tool.

Keep the full transfer denominator, all physical refusals, contacts and losses. Report true and false confirmations, missed physical hits, accepted registrations in error by more than 1 mm, withdrawals, false holds on accurate readings, true confirmations lost and scope of positive support. Report 4,000 paired whole-start bootstrap intervals on the primary contrast. Include fresh extra pixels, retained sparse ray count, conditional measurement requirements and CPU time. Preserve one useful veto if observed and at least one failure. This remains a synthetic design study with no assertion of spare pixels, processor timing, camera accuracy or usable edge geometry on a rover.
