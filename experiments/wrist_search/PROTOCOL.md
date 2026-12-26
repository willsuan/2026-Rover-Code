# May the wrist turn to reach the marker?

Every controller in the [camera-only release study](../arm_direct/) inherited the same heading. The receiving planner had chosen it before the requested marker entered the search. Some clear paths therefore landed outside the requested 5 mm disk. On those earlier data, 16 matched and 11 shifted camera forecasts were already farther than 5 mm from the goal. They motivate this study and contribute no test results.

A receiving task may constrain orientation. This experiment explicitly assumes the tool can be released at **any heading reachable with a turn in [−1,1] radians**. The additional freedom is unavailable to an orientation-constrained task. The marker still refers to the center of the same handle. A changed heading can move the head and jaws a great deal, even when that center barely moves.

## Freeze the decision before contact

Use the [existing stationary camera reader](../arm_direct/) and the same fitted models. Retain its observed grip, its two camera windows, all earlier refusals and identical known obstacle measurements. If the projected point forecast already reaches the disk, the turn-aware methods in that family retain the exact earlier command. A pre-grasp forecast never establishes success. Require the stored command and every new selection to be frozen before simulation, material labels or true tool masks become available.

For a measured release point in tool coordinates, rotate the world marker into the candidate axes, remove the original geometric estimate of the grip displacement, then remove the existing camera residual. Evaluate the same state kernel with only its turn entry changed. This extrapolates a correction previously learned at headings chosen by another planner. Also try geometry alone with no kernel correction.

For each trial turn, form the [two command disks and measured forbidden rectangles](../arm_direct/PROTOCOL.md). Retain the 19.999 mm offset radius, 38.999 mm jaw displacement radius and expanded rectangles. Only seek a proposal with predicted error at most 5 mm. A disk or rectangle that excludes this whole neighborhood can rule out the turn. Rectangles disjoint from the neighborhood cannot affect a successful candidate. Use the earlier boundary search on the remaining constraints, and independently recheck each new command with the original wrist, footprint and hand limits across all three measured center hypotheses. Keep all search-budget failures as unsuccessful requests or the earlier fallback.

## Evaluate the methods on the same starts

| Method | Change from the existing reader |
| --- | --- |
| Fixed geometry | Prior projected release with geometry alone |
| Moving geometry | Same geometric estimate at 41 turns from −1 through +1 in 0.05 rad increments |
| Fixed | Prior projected release with a camera correction |
| Coarse | Use that correction with the original nine wrist choices, spaced 0.25 rad apart |
| Limited | Use the 0.05 rad grid but allow at most 0.25 rad from the prior turn |
| Fine | Use all 41 turns with camera correction |
| Guarded | Include a forecast margin and independent endpoint perturbations |
| Fixed veto | Withhold the fixed release if its point forecast misses the circle |
| Guarded veto | Withhold when the prior point misses and no guarded replacement survives |

A new turn must differ from the original. Ordinary selectors minimize predicted distance, breaking near-exact ties by change in heading and then absolute turn. If none qualifies, return the fixed command. Test guarded candidates in addition to the ordinary ones using 1.1 mm and 3.25 mm insets of both disks and expansions of the rectangle union. Require predicted distance plus the previously calibrated radius at most 5 mm. Recheck with every combination of a ±0.025 rad variation or no variation in heading and a ±1 mm axial displacement in one of the two world coordinates or no displacement. That gives 15 nominal or perturbed endpoints. Refuse perturbations outside the turn range. Prefer the smallest change in heading among surviving candidates, then the smaller forecast bound. The perturbations never enter any physical command. They approximate sensitivity and cannot prove clearance along the arm's path.

## Held comparisons

Use 192 matched targets, 192 shifted appearances and 72 non-targets from the earlier [scene schedule](../arm_futures/PROTOCOL.md), beginning at seeds 1291100000, 1291101000 and 1291102000. Sample a fresh independent marker uniformly in area in the 12 mm receiving disk. Keep 12 software-check starts per group beginning at 1291120000 with the same spacing. Use only older examples to investigate numerical behavior before freezing the trial program.

The primary comparison is guarded minus fixed on verified 5 mm placements across **all** matched starts. Report 1, 5 and 10 mm hits, forecast triggers, changed turns, motion refusals, unintended contacts, dropped grips, other failures, verified custody and holds. Simulate each distinct chosen command once per start with the same free-tool dynamics. Check matching lift histories where both reached departure. Count all failed commands. Omit motion on any non-target and record an attempted wrong-tool proposal separately. Keep observed endpoint distances and heading errors conditional on verified releases. Estimate 95% percentile intervals by 4,000 paired resamples of whole starts. Include terminal accuracy and the cost of any extra intervention, including the added wrist rotation and elapsed simulated time.

Time the camera-only decision from identical decoded inputs on one host thread after warmup. Show both the complete path including holds and a separate triggered search cost. Exclude loading, capture, simulation and ground truth. Save selected turns, their feasible and excluded offsets, actual physical branches, a retained failure or refusal and every forecast used in the illustration. Example selection after scoring is illustrative only.
