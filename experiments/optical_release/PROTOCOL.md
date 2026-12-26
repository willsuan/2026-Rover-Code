# Can the cameras confirm that the tool is still at the goal?

The gripper can reopen after placing the tool outside the requested 5 mm circle. It can also remain empty if the tool moves later. Conversely, a single image of the tool near the right place cannot establish whether the fingers released it. This diagnostic measures the value of each observation with the release predictor and the existing mechanical witness kept separate.

The scope is a virtual bench with a known receiving location, known dimensions for one rigid proxy tool and two stationary calibrated cameras. The pre-grasp renderer and the MuJoCo load have different geometry. Here the measured silhouette is a rendering of the MuJoCo collision solids, which also define the tool model in the optical fit. This is favorable to registration. No claim about recognizing unfamiliar tools, full custody or real release accuracy follows.

## Freeze the command, then measure

Use the [camera-only projected release](../arm_direct/) with its original checks and a fresh uniformly sampled marker within 12 mm of the receiving point. Never change the proposed grip, heading or endpoint using the later cameras. Retain every initial hold. Execute accepted target commands using the free-tool simulator and its independent release witness. Do not attempt a non-target. All subsequent measurements are extra input to the **post-transfer** study only.

For each independently verified release, copy the same final simulator state after its existing 300 ms stationary hold. Run two additional 400 ms observations with the previous actuator targets fixed and gravity compensation enabled. Pair the noise draws.

- **Settled** keeps the scene undisturbed.
- **Pulse** applies a horizontal 4 N external force to the load for 24 ms starting 40 ms into this additional observation. The direction is uniform and independent of the command. This is an imposed challenge, separate from any operational fault rate. The earlier release verification remains unchanged. Stop the observation at any new gripper or obstacle contact.

For an earlier failed motion retain the failure in both rows with no additional movement. For the first 24 matched and first 24 shifted starts, also retain separate trials with the [low-friction and stuck-gripper interventions](../arm_futures/INTERRUPTIONS.md) on originally verified releases. Require the lift prefix to match. Count earlier holds and failures and report the number actually challenged. For stopped trials use the last available controller observations. A stopped trial has no verified endpoint. Apply no post-stop stimulus.

## Optical measurement

Ray-cast the actual simulator solids at the two existing camera poses, including occluding links, jaws and fixed blocks. Convert range to axial metres. Discard geometric IDs and add the existing [disparity noise, dropout and common frame bias](../grip_depth/scene.py). Use five new 160 × 160 depth exposures per eye. On completed trials these occur 320, 340, 360, 380 and 400 ms into the observation. No RGB, gripper state, requested marker, predictor output or simulator body data enter localization.

1. Use per-ray median height where two or more samples are available. Ignore heights outside −32 to 52 mm. Form soft foreground evidence around a 14 mm crossing.
2. Integrate a three-rectangle silhouette over the measured receiving region, sweeping headings every 4° and testing translations within ±56 mm in the tool axes at a 2 mm pitch. Refine orientation at 0.5° near the peak, interpolate translation and retain the strongest coarse alternative at least 8 mm away. Compare a top-plane projection at 32 mm with a wall-aware midpoint at 23 mm.
3. Fit a subpixel pose to the original measured ray evidence. For each exposed side, use the smaller outward distance at either the 14 mm threshold or the actual modeled top. Iterate a regularized Gauss–Newton update on x, y, yaw and width, sharpening the soft distance transition from 3 mm to 0.7 mm. Reject insufficient support, points on search limits and large corrections.
4. Require corroboration in both eyes. Retain controls using just the first eye, just the joint raster estimate and the joint edge fit before the independent per-eye check. Freeze all support tests and the uncertainty scale before held trials.

The development checks used earlier transfer starts and 16 sets of posed geometry solely to inspect the solver. Keep the original effects of estimating marker distance with no margin, a fixed margin and a calibrated variable radius. Calibrate radii on separate accepted starts at rank `ceil(0.95 × (n + 1))`, using the worst localization error across the available settled and pulse observations in each start. Use the same rank for the maximum ratio of error to estimated scale. Measure coverage by start and per accepted observation. Calibration describes simulated localization conditional on available views. It cannot bound a contact, detect a common reference change or establish support under the object.

## Decisions and comparisons

The gripper-only control knows slide positions in metres and no simulated forces. It looks for both jaws having closed followed by five open observations. Include stronger controls combining that signal with the pre-pick point or uncertainty-aware prediction. Compare an independent optical point test, a one-eye optical test, a two-eye optical interval and the combination with jaw evidence. A radius-qualified confirmation requires estimated distance plus radius at most 5 mm. Record ambiguous decisions and unavailable measurements separately from estimated misses.

A true 5 mm outcome requires independently verified transfer, observed contact on the tool, no added unintended contact, open jaws, continued table contact, low terminal speed and actual final handle center within the circle. Report true and false confirmations, missed true hits, attempted transfers, earlier holds, verified custody, losses, contacts and failures. Separate the earlier mechanical ledger from the later observation. The main contrast is the change in false confirmations on all matched pulse starts for jaws plus the calibrated two-eye interval against jaws alone. Report the cost in genuine hits on those same starts and separately on undisturbed starts. Use 4,000 whole-start paired resamples for 95% percentile intervals. Never pool counterfactual rows as independent trials.

Separately change the reported calibration on the *settled* matched observations by 8 mm horizontally in one or both cameras and withhold one camera. All original depth bytes and mechanics stay unchanged except the explicit missing-eye control. Keep these results separate. The shared change intentionally probes a weakness of optical consensus.

| Use | Starts | First seed |
| --- | ---: | ---: |
| Calibration, matched | 96 | 1290100000 |
| Matched | 144 | 1290101000 |
| Shifted appearance | 96 | 1290102000 |
| Non-targets | 72 | 1290103000 |

Use the [earlier arm scene schedule](../arm_futures/PROTOCOL.md) with these fresh seeds. Post-transfer noise follows the simulated depth style only. The shifted appearance condition is principally a different *pre-grasp* input. Twelve-case software pilots in each group start at 1290120000 with the same spacing. Use separate pilot radii and at most four stopped trials per eligible group. Report timing on one host thread after warmup from decoded arrays, excluding acquisition, simulation and file access. Export measured views for a verified case, a moved payload, a misleading or ambiguous observation and a stopped transfer where available.
