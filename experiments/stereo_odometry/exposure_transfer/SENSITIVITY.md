# Independent arithmetic and sensitivity checks

The [primary comparison](PROTOCOL.md), image treatments, decision rules and test code are frozen. This is a secondary analysis of the **same** streams. It cannot change the selection or turn a failed criterion into a pass. The following questions were specified after development on section 22, before examining any evaluation outcomes. The original references come from previously studied sections.

1. **Does a second measurement agree?** For sections 12 and 20, all conditions and all six readers, reconstruct every 10 m chord independently by starting each window at identity and composing only that interval's transforms. Advance a second pointer on the surveyed arc length to identify endpoints. Reject the window if any required step is missing. Require the original supported and successful counts and agreement to 0.000001 mm on the median, p95 and maximum error where supported.
2. **Does success depend on one threshold?** Count windows within 50, 80, 100, 125, 150 and 200 mm. Show a separate diagnostic mean of absolute error capped at 250 mm with 250 mm assigned to unsupported windows. That penalty is an arbitrary scoring choice. Include median signed error to reveal possible underestimation or overestimation of distance. Do not use this to correct scale.
3. **Do overlapping windows dominate?** Start at each of 0, 2, 4, 6 and 8 m of surveyed travel in turn. For each offset, sample a sequence of windows that share at most an endpoint. Begin the next window at the previous end, even if that window was unsupported. Report all offsets for each route. These are correlated subsamples of the same experiment. Give no independent sample confidence claim.
4. **Does better distance imply better direction?** Compare Raw and Adaptive on their shared launch prefix using the same surveyed initial camera orientation. Measure horizontal bearing error over 10 m of travel. Also compare the magnitude of 3D turns over adjacent 10 m legs on every paired continuous chain, using [the existing shape diagnostic](../trails/drift.py). This second measure is invariant to the unknown heading at a restart. It loses the sign of the turn.

## Additional camera-only check

The following diagnostic was specified during the image replay, before viewing evaluation results. A treatment that changes with exposure may make features less consistent across two consecutive frames. Count transitions on the same evaluation routes without loading any surveyed positions.

* Assign each pair of successive frames to exactly one group based on the two Adaptive treatment states. Keep steady unchanged, steady corrected and changed treatment separate. Assign any transition touching an unusable exposure to a fourth group. A transition between two different corrections counts as a change.
* Use exactly those frame pairs across all six methods. Count intervals, accepted estimates, losses and gains against Raw, full-resolution recovery attempts, and median and 10th percentile stereo support. Include every rejected interval with zero usable inliers. This convention measures available support across the whole clock.
* Do not infer a causal penalty for changing treatment. The changes coincide with variations in scene and severity. Earlier failures and restarts can affect later stages. These summaries cannot change the original score or selection.

Only aggregate results may leave the private run. Keep recordings and per-window observations locally. No additional routes or camera interventions enter these checks.

## Observed discrepancy

The original statistic tolerance failed once, on the maximum for Uniform under the artificial veil in section 12. The maximum error from the independent calculation differed by 1.01734 nanometres from that of the integrated track. All 48 possible, supported and successful window counts agreed. The 1 nanometre criterion stays fixed. The strict command stops on the discrepancy. Select `--retain-failure` to emit the diagnostic table with its failed row marked. An empty check field means there was no supported window for that stream.

To investigate after observing the discrepancy, compare each independently composed window vector `v` to the corresponding difference of integrated positions. The original full chain effectively measures `norm(R @ v)`, where `R` is the accumulated 3 × 3 rotation at the beginning of that window. An orthogonal matrix would leave this length unchanged. Floating-point products can accumulate a small departure from orthogonality. The extra columns report the largest individual gap before and after applying that start rotation for diagnosis and the largest Frobenius norm of `R.T @ R - I` across supported starts. Those columns never replace any error metric or change any count.

On this stream, the largest individual difference was 1.1627233 nm. Including the accumulated start rotation for diagnosis reduced it to 0.0002967 nm. The maximum rotation defect was 3.14 × 10⁻¹⁰. The discrepancy is consistent with this numerical effect. The original check still fails.

## Where the extra successes came from

After seeing the total gains, we separated changes on shared windows from successes on windows Raw could not measure. Use `--show-coverage` to print those counts. For each condition, subtract losses on common windows from gains on common windows, add successes from restored coverage and subtract previously successful windows lost to a gap. This recovers the total change. The split is descriptive and has no effect on selection.
