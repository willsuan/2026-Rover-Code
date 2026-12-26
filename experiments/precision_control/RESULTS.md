# A more accurate position did not beat the original controller

**Keep the Incumbent for subsequent simulations.** With a common command-and-gyro velocity estimate, the 5 Hz Precision reader raised settled, contact-free arrivals from 58 to 111 out of 256 requests. The original 10 Hz Incumbent, which also estimates velocity from stereo, still reached 136 goals with three fewer strikes. Replacing it failed the [predeclared decision](PROTOCOL.md).

[Open the offline review](evidence/review.html) · [Every outcome](evidence/outcomes.csv) · [Paired intervals and case IDs](evidence/comparison.json) · [Reproduce](README.md)

Download and open the HTML locally. Every case uses its own closed-loop mechanical simulation, including an independent coast through 8.2 s. No encoder, second absolute fix or simulated physical score reaches a motion estimate. The independent veto can only interrupt requests. No live system was tested.

## Did each assigned request succeed?

Cells give **arrivals / strikes**. Every refusal stays in the denominator. All refusals were identical across policies and came from the initial survey finding no clear option. Combined and ordinary are independent draws. The remaining panels reuse the first 64 or 32 combined roads with one intervention and cannot be added to the independent count. Changes to appearance apply to the motion camera after the independent launch survey.

| Group | Requests | Declines | Precision | Targeted | Keyframe | Local | Targeted native | Incumbent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 256 | 8 | 111 / 24 | 58 / 24 | 37 / 21 | 37 / 21 | 132 / 22 | 136 / 21 |
| Ordinary | 128 | 0 | 126 / 0 | 125 / 0 | 111 / 0 | 90 / 0 | 125 / 0 | 127 / 0 |
| Restored | 64 | 2 | 32 / 4 | 32 / 4 | 8 / 4 | 6 / 4 | 47 / 5 | 46 / 5 |
| Bands | 64 | 2 | 24 / 4 | 15 / 4 | 10 / 3 | 6 / 4 | 23 / 5 | 11 / 3 |
| Soft | 64 | 2 | 14 / 3 | 13 / 4 | 9 / 3 | 6 / 4 | 24 / 5 | 19 / 5 |
| Glare | 64 | 2 | 12 / 4 | 9 / 3 | 7 / 3 | 6 / 4 | 17 / 3 | 18 / 2 |
| Blind | 64 | 2 | 6 / 4 | 6 / 4 | 6 / 4 | 6 / 4 | 6 / 4 | 6 / 4 |
| Changed | 64 | 2 | 34 / 6 | 21 / 6 | 14 / 6 | 6 / 6 | 31 / 6 | 35 / 6 |
| Raised | 32 | 1 | 17 / 2 | 10 / 2 | 6 / 0 | 2 / 2 | 15 / 3 | 18 / 3 |
| Lowered | 32 | 1 | 18 / 2 | 11 / 2 | 7 / 2 | 2 / 2 | 18 / 3 | 17 / 3 |
| Pitch | 32 | 1 | 13 / 2 | 12 / 2 | 0 / 2 | 2 / 2 | 17 / 3 | 17 / 3 |

Arrival requires position within 80 mm and heading within 0.08 rad at 8.2 s, low translation and turn rates throughout the last 200 ms, no refusal or hold and no non-tire contact force over 1 N at any physical solve. A strike counts even if the controller missed it. Bands helped Precision relative to Incumbent, but also introduced one more strike. Under glare Precision had only 12 arrivals and four strikes, against 18 and two for Incumbent. Every method managed just six arrivals on the blind panel.

## Paired comparisons on the 256 combined requests

Each row compares Precision with a reference on the same roads. Gains and losses count changes of the binary arrival label. Differences are in percentage points. The 95% intervals use 4,000 paired resamples of whole roads. Only the arrival comparison with Targeted was primary. Other comparisons are descriptive. Identical sparse strike labels do not prove equal risk.

| Reference | Gains | Losses | Change, pp (95% interval) | New strikes | Removed | Strike change, pp (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Targeted | 59 | 6 | +20.70 (+15.23 to +26.56) | 0 | 0 | +0.00 (+0.00 to +0.00) |
| Keyframe | 78 | 4 | +28.91 (+23.05 to +34.77) | 4 | 1 | +1.17 (-0.39 to +3.12) |
| Local | 77 | 3 | +28.91 (+23.05 to +34.77) | 3 | 0 | +1.17 (+0.00 to +2.73) |
| Targeted native | 23 | 44 | -8.20 (-14.45 to -1.95) | 3 | 1 | +0.78 (-0.78 to +2.34) |
| Incumbent | 23 | 48 | -9.77 (-16.02 to -3.12) | 4 | 1 | +1.17 (-0.39 to +3.12) |

Precision and Targeted hit the same 24 roads. Against Incumbent, Precision added four incidents and removed one. The first new contact occurred inside the assigned image gap on roads 120, 141 and 175. The other occurred after the return on 102. The removed incident on 20 came before the outage. On all five roads the two policies first issued different requests at 200 ms, well before the missing frames. These timings alone do not identify a cause.

| Combined road | Strike observed in | First non-tire solve, s | Sampled hold, s | Missing from / return, s | Part at peak |
| ---: | --- | ---: | ---: | ---: | --- |
| 102 | Precision | 4.358 | 4.360 | 2.2 / 3.0 | Front left arm |
| 120 | Precision | 4.844 | 4.860 | 4.4 / 5.2 | Rear right arm |
| 141 | Precision | 5.284 | 5.300 | 4.8 / 5.6 | Rear left arm |
| 175 | Precision | 3.660 | 3.660 | 3.0 / 3.8 | Rear right arm |
| 20 | Incumbent | 3.672 | 3.680 | 5.4 / 6.2 | Rear left arm |

## Why the estimate and the result differ

The 248 departures include later holds and strikes. Goal distance is measured at the end of coast. Request variation sums successive 100 ms speed changes, averaged over the two sides. Unseen strikes never exceeded the contact threshold at a 20 ms endpoint. Delayed strikes first showed at an endpoint later than the initial positive solve. A hold and a failure to settle can overlap.

| Policy | Arrivals | Strikes | Later holds | Unseen | Delayed | Unsettled | Median goal mm | 95th mm | Mean variation m/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Precision | 111 | 24 | 23 | 1 | 21 | 61 | 80.32 | 1080.72 | 3.432 |
| Targeted | 58 | 24 | 23 | 1 | 18 | 55 | 122.59 | 1082.71 | 3.326 |
| Keyframe | 37 | 21 | 20 | 1 | 19 | 59 | 175.17 | 1068.23 | 3.391 |
| Local | 37 | 21 | 20 | 1 | 20 | 49 | 309.28 | 1008.75 | 2.928 |
| Targeted native | 132 | 22 | 21 | 1 | 19 | 40 | 66.95 | 1027.52 | 3.112 |
| Incumbent | 136 | 21 | 21 | 0 | 16 | 40 | 68.29 | 1017.02 | 3.131 |

Mean distances below are in millimetres across departures. The first four columns remove the initial fix to measure motion drift at a timestamp or over a stated period. **At decisions** and **Final map** retain the startup fix and compare the controller's estimated location with its simulated location. **Off plan** measures actual distance from the timed path. At 5 s the run is still in progress. The last 3.2 s extend beyond the pose model's fitting horizon without a reset.

| Policy | 5 s | 8.2 s | First 5 s | Last 3.2 s | At decisions | Final map | Off plan at 5 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Precision | 15.50 | 13.19 | 9.10 | 14.70 | 16.70 | 20.44 | 134.80 |
| Targeted | 52.88 | 68.59 | 23.13 | 66.20 | 38.04 | 72.62 | 135.60 |
| Keyframe | 89.18 | 122.51 | 40.15 | 113.77 | 60.98 | 125.24 | 149.76 |
| Local | 129.66 | 299.72 | 73.92 | 214.15 | 99.33 | 301.15 | 161.73 |
| Targeted native | 43.21 | 56.27 | 20.03 | 54.49 | 32.85 | 60.40 | 120.24 |
| Incumbent | 43.84 | 55.80 | 20.00 | 56.01 | 33.39 | 59.92 | 121.01 |

The final motion error dropped to 13.19 mm, but the rover still failed to settle on 61 Precision requests against 40 Incumbent requests. Even with the same Targeted position estimator, feeding its own optical velocity to the response fit changed 58 arrivals to 132. This motivated the [separate velocity experiment](VELOCITY.md). These closed-loop outcomes include changes in subsequent motion and imagery.

### Does the 80 mm limit explain the difference?

![Arrival sensitivity to the distance limit and mutually exclusive terminal labels](evidence/boundary.svg)

Of the 59 gains against Targeted, 57 came on roads where Targeted missed distance alone. In the other two it failed to settle. All six losses were distance failures. Only 21 of the 59 gains and two of the six losses kept the same winner for **every** limit from 60 to 100 mm. Across those three displayed radii Incumbent remained ahead.

Against Incumbent, Precision lost 48 arrivals. On 27 it missed distance alone, on 17 it failed to settle and on four it missed heading after passing the preceding checks. The [ordered count](BOUNDARIES.md) places a strike ahead of a settling failure, so 60 Precision failures appear in the unsettled column while 61 requests failed the physical settling check. The [full breakdown](evidence/boundary.json) includes every policy and panel. This is a retrospective diagnostic. The original 80 mm decision stands.

### Forces between observations

![Substep force readings and the corresponding 20 ms endpoints for every completely missed drive](evidence/missed.svg)

Across all panels, the physical scorer found six drives with strikes entirely missed by the 20 ms latch. In combined 220, the Precision left middle arm first registered 87.66 N at 4.996 s, reached 91.10 N later, and showed zero at the ends of all three affected intervals. Targeted also struck on road 220, peaking at 121.69 N. The [force samples](evidence/missed.csv) include every affected interval. They are simulated normal forces, with no physical load or injury interpretation.

## What happened when the images returned?

The [supplementary analysis](RETURNS.md) used a shared anchor one second before the first returned pair. Each drive had eight scheduled 100 ms slots within the gap. **Before** measures displacement error at the last missed slot, 900 ms after that anchor. The next two columns use the return and 200 ms later. The 10 Hz readers received one more exposure between anchor and loss. Different intervals and trajectories prevent isolating a pure image correction. Optical support definitions are [reader specific](REVIEW.md). Active means steering was still possible at return. Slowing is a measured speed reduction across the loss.

| Policy | Arrivals | Strikes | Departures | Active | Immediate support | ≤200 ms | Before mm | Return mm | 200 ms later, mm | Slowing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Precision | 111 | 24 | 248 | 240 | 248 | 248 | 59.19 | 5.12 | 5.65 | 124 |
| Targeted | 58 | 24 | 248 | 239 | 0 | 248 | 60.25 | 66.52 | 67.13 | 122 |
| Keyframe | 37 | 21 | 248 | 241 | 248 | 248 | 64.09 | 26.04 | 30.64 | 123 |
| Local | 37 | 21 | 248 | 243 | 0 | 0 | 60.03 | 66.42 | 79.24 | 108 |
| Targeted native | 132 | 22 | 248 | 241 | 0 | 248 | 50.23 | 55.03 | 55.6 | 127 |
| Incumbent | 136 | 21 | 248 | 240 | 0 | 248 | 50.97 | 55.87 | 56.67 | 129 |

Precision regained support on the first receipt for all 248 departures. Targeted and both native controls first regained support 100 ms later. The low error **after** the return obscures larger error while the camera was still missing. On the first 64 paired roads, [restoring the omitted exposures](evidence/image_changes.json) changed arrivals from 33 to 32 for Precision, 19 to 32 for Targeted, 31 to 47 for Targeted native and 34 to 46 for Incumbent. Restoring images left Local's motion unchanged.

On 72 requests the loss overlapped the last two seconds of planned driving. Of the 70 Precision departures, only 38 actually slowed across this interval. Precision reached 31 goals compared with eight for Targeted and 27 for Incumbent. Against Incumbent there were 13 gains and nine losses, a difference of +5.56 points with a paired interval from −6.94 to +18.06. For the other 184 requests the counts were 80, 50 and 109 respectively. This timing split was examined after the first overall counts and cannot establish a subgroup benefit. [Every receipt](evidence/returns.csv) and [both groups](evidence/returns.json) retain refusals.

### Four cases to inspect

The [review](evidence/review.html) uses [fixed example rules](REVIEW.md). Select a case, scrub through the absent-image markers and compare the simulated and estimated paths. The label above each track always describes the end of the drive.

* **Combined 1.** Both slowed during the gap from 5.4 s to the return at 6.2 s. Planar speed fell by 0.162 m/s for Precision and 0.178 m/s for Targeted. Precision finished 77.19 mm from the goal, just inside the 80 mm limit. Targeted finished 139.40 mm away.
* **Combined 12.** Both accelerated by about 0.15 m/s despite a gap overlapping the final approach. Precision had the more accurate final map position, 9.22 mm error against 61.37 mm, yet finished 151.03 mm from the goal. Targeted arrived 58.51 mm away.
* **Glare 15.** Precision finished 191.69 mm from the goal and Targeted 56.48 mm away. The moving saturation treatment ended at 5 s.
* **Blind 0.** Both missed by 219.61 mm with no motion images. The parked survey was still available.

The [blind numerical check](evidence/blind.json) found agreement on all 64 arrival and strike labels. Physical histories matched exactly within two groups, Local with Precision and Keyframe, and Incumbent with Targeted and Targeted native. Between groups the native integration order rounds translational speed earlier. Across the 62 departures the largest horizontal estimate difference up to the first different issued request was 6.45 nanometres. Later simulated centers could diverge by up to 10.09 mm. See the [per-road check](evidence/blind.csv).

## A separate hypothesis for short outages

A [development screen](hybrid/SCREEN.md) kept the 248 Incumbent histories fixed and tried several forward-speed estimates without steering. Its displacement origin is the last received 10 Hz frame, 100 ms later than the shared anchor above. Of 248 departures, 247 had a supported anchor and eight were held by the first return. The forecasts used already completed requests, preceding optical velocities and measured yaw. The simulated motion appears only in scoring.

| Method | Mean speed error, mm/s | Mean error over missed slots, mm | Last miss mean, mm | Last miss p95, mm | Final approach mean, mm | Final approach p95, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 66.66 | 31.73 | 50.79 | 126.53 | 61.05 | 114.18 |
| Constant | 84.84 | 33.01 | 70.14 | 153.53 | 74.78 | 153.12 |
| Fixed | 49.35 | 23.21 | 41.42 | 136.43 | 56.13 | 180.65 |
| Identified | 31.72 | 15.77 | 30.64 | 107.45 | 38.80 | 156.78 |
| Blend | 39.57 | 19.92 | 33.46 | 92.05 | 43.97 | 107.04 |
| Conditioned | 29.65 | 14.91 | 29.08 | 104.94 | 36.66 | 133.88 |

The selection rule chose Conditioned. Last-missed displacement improved on 187 drives, regressed on 57 and tied on four. Its final-approach 95th percentile **worsened** to 133.88 mm. Blend had a lower 95th percentile in both groups shown. This is a reused development set. It only proposes a method for [new closed-loop comparisons](hybrid/PROTOCOL.md). The [screen summary](hybrid/evidence/screen.json) and [per-drive errors](hybrid/evidence/screen.csv) are separate from the primary results.

## Audit trail

The two physical generations matched across 5,184 histories on 864 requests from 384 independent base roads. Both scoring passes rebuilt 178,075 steering decisions with the same outcomes. The [checksums](evidence/SHA256SUMS) cover the primary comparison and its CSV. Supplementary files identify the comparison, underlying manifests or inputs they depend on. The [local checks](README.md#inspect-the-published-comparisons) can rebuild aggregates from the rows. Verifying simulated mechanics, exposures and commands requires full regeneration. No result measures onboard timing, terrain transfer or real-world safety.
