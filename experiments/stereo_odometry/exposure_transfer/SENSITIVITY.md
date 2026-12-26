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
