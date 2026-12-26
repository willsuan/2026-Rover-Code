# Fresh optical velocity increased arrivals and introduced six new strikes

**Retain the existing 10 Hz reference.** Weighted raised contact-free settled arrivals from 176 to 232 on 384 paired requests with the same 5 Hz position estimator. It also added six strike cases and removed four. It failed the [registered criteria](../VELOCITY.md). The simpler Direct control had the most arrivals, 239, and 43 strikes. Its role was fixed as a control. Neither correction qualifies for deployment.

[Open the paired review](evidence/review.html) · [All outcomes](evidence/outcomes.csv) · [Report and disagreement IDs](evidence/comparison.json) · [Reproduce](../README.md)

This separate controller test used new simulated roads and no wheel readings. Each policy changed its own requests and later observations. The two corrections used fresh stereo pairs when available at 200 ms intervals and updated only the latest two completed velocity intervals. Weighted applied the existing position model's near-edge weights. Direct used the full reliable optical residual. Both limited the implied velocity change to 0.30 m/s. The comparison with Precision isolates that feedback change. No physical pose, withheld speed, later absolute fix or future image entered the update. The independent hold could interrupt any request.

## Did the controller arrive and stay clear?

Each cell gives **arrivals / strikes**. Pooled contains only the two independent combined draws below it. The other interventions reuse the first combined indices apart from the independent ordinary draw. Each rate retains assigned requests, including preflight refusals. Of the 11 combined refusals, ten had no clear option and one had insufficient ground evidence. These decisions were common to all five policies.

| Group | Requests | Declines | Weighted | Precision | Direct | Targeted native | Incumbent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 384 | 11 | 232 / 44 | 176 / 42 | 239 / 43 | 215 / 43 | 215 / 43 |
| Combined | 192 | 5 | 107 / 24 | 89 / 22 | 113 / 24 | 104 / 23 | 108 / 23 |
| Repeat | 192 | 6 | 125 / 20 | 87 / 20 | 126 / 19 | 111 / 20 | 107 / 20 |
| Ordinary | 96 | 2 | 90 / 0 | 90 / 0 | 90 / 0 | 90 / 0 | 90 / 0 |
| Restored | 32 | 0 | 23 / 4 | 19 / 5 | 23 / 3 | 25 / 3 | 24 / 4 |
| Bands | 32 | 0 | 17 / 4 | 17 / 4 | 17 / 4 | 8 / 5 | 7 / 5 |
| Soft | 32 | 0 | 11 / 5 | 3 / 5 | 13 / 5 | 13 / 5 | 12 / 5 |
| Glare | 64 | 2 | 23 / 8 | 14 / 8 | 27 / 7 | 13 / 8 | 21 / 8 |
| Blind | 32 | 0 | 3 / 5 | 3 / 5 | 3 / 5 | 3 / 5 | 3 / 5 |
| Changed | 32 | 1 | 20 / 2 | 16 / 2 | 19 / 2 | 17 / 2 | 16 / 2 |
| Raised | 16 | 0 | 8 / 2 | 7 / 1 | 8 / 2 | 9 / 2 | 11 / 2 |
| Lowered | 16 | 0 | 9 / 2 | 7 / 1 | 8 / 2 | 10 / 2 | 11 / 2 |
| Pitch | 16 | 0 | 8 / 2 | 5 / 1 | 7 / 2 | 10 / 2 | 10 / 2 |

The two draws differed materially. Weighted gained 23 and lost five arrivals against Precision in the first draw. In the second it gained 43 and lost five. Ordinary requests tied at 90 of 96 with no contact. Each camera mount intervention had one additional Weighted strike relative to Precision, all on the same underlying road 12. These are correlated failures. Blind motion was poor across policies. Three out of 32 reached the goal and five struck.

### Paired outcomes on all 384 primary requests

Differences are Weighted minus each listed control in percentage points. The 95% intervals are percentile bootstrap intervals from 4,000 paired draws of whole requests. Only the Precision arrival contrast was primary. Other contrasts and the smaller diagnostic panels are descriptive.

| Reference | Gains | Losses | Change, pp (95% interval) | New strikes | Removed | Strike change, pp (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Precision | 66 | 10 | +14.58 (+10.68 to +19.01) | 6 | 4 | +0.52 (-1.04 to +2.08) |
| Direct | 5 | 12 | -1.82 (-4.17 to +0.26) | 3 | 2 | +0.26 (-0.78 to +1.56) |
| Targeted native | 31 | 14 | +4.43 (+1.04 to +7.81) | 2 | 1 | +0.26 (-0.52 to +1.30) |
| Incumbent | 33 | 16 | +4.43 (+0.78 to +7.81) | 2 | 1 | +0.26 (-0.52 to +1.30) |

Direct's seven additional arrivals compared with Weighted are compatible with sampling variation. The point estimate and the added incidents still matter to the fixed decision. Weighted had more strikes than every pooled control. Even against Incumbent, the arrival gain came with new contacts on combined 126 and 137, and one removed contact on combined 158.

## Where velocity changed

For every scored drive, compare the corrected and original velocities on **that same motion history** to the withheld midpoint-heading displacement. Include all intervals feeding a later plan, including fallbacks. Average absolute errors within each departure before averaging across departures. All 373 departures supplied at least one usable pair of intervals. The 11 refusals had no velocity estimate. The two methods produced different physical histories.

| Method | Intervals | Prior error, mm/s | Corrected error, mm/s | Change, mm/s (95% interval) | Corrected p95, mm/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted | 25,226 | 83.59 | 35.91 | −47.68 (−49.75 to −45.70) | 58.30 |
| Direct | 25,222 | 84.95 | 19.53 | −65.41 (−67.62 to −63.22) | 39.82 |

Both lowered their own average absolute speed error on all 373 departures. This did not guarantee a settled arrival. Each method had 35 possible correction windows per request. The [status strings](evidence/outcomes.csv) distinguish an inhibited plan, missing frame, stale observation, failed fit and bounded update.

| Method | Accepted | Capped | Missing | Stale | Inhibited | Refusal | No anchor, invalid or weak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 10,658 | 130 | 1,463 | 362 | 442 | 385 | 0 |
| Direct | 10,575 | 217 | 1,458 | 361 | 444 | 385 | 0 |

### Why a returned view cannot supply immediate velocity

During the assigned eight missed exposures a 5 Hz observer loses four eligible stereo updates. It can estimate **position** from an older anchor when the first image comes back. Velocity requires a valid pair spanning exactly 200 ms. Every active Weighted return rejected the older pair as stale. Of those 362 active returns, 358 got an accepted velocity correction 200 ms later, two were capped and two had been inhibited by then. The previous corrections could remain in the controller's two-second history only at their original times. None filled a missing interval.

The [return analysis](../RETURNS.md) measures horizontal displacement error from a common anchor at the last missing slot, the first return and 200 ms later. The columns cover different elapsed intervals and different trajectories across controllers. Support means position evidence under each reader's own rule. Active means the controller could still use the returned image. Slowing compares measured path speeds over two 200 ms windows and never controls a request.

| Policy | Arrivals | Strikes | Departures | Active | Immediate support | ≤200 ms | Before mm | Return mm | 200 ms later, mm | Slowing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 232 | 44 | 373 | 362 | 373 | 373 | 50.25 | 4.84 | 5.43 | 202 |
| Precision | 176 | 42 | 373 | 357 | 373 | 373 | 56.11 | 5.1 | 5.67 | 193 |
| Direct | 239 | 43 | 373 | 361 | 373 | 373 | 46.68 | 4.87 | 5.44 | 206 |
| Targeted native | 215 | 43 | 373 | 360 | 0 | 373 | 46.1 | 49.97 | 50.39 | 203 |
| Incumbent | 215 | 43 | 373 | 362 | 0 | 373 | 46.43 | 50.35 | 51.13 | 203 |

The 10 Hz controls reported optical support 100 ms after receipt. Their last pre-gap image was also 100 ms later than the shared anchor. [Restoring the original exposures](evidence/image_changes.json) on the first 32 matched draws changed arrivals from 20 to 23 for Weighted, 16 to 19 for Precision, 21 to 23 for Direct, and 23 to 24 for Incumbent. Every Weighted drive changed a request. Its strike on road 30 disappeared while Precision acquired one there.

### All ten lost arrivals overlapped the final approach

The [timing split](evidence/returns.json) places a request in the final approach if its missing exposures overlapped 5.2 to 7.2 s. This assigned clock includes acceleration. Of 105 departing Weighted drives in that group, 69 physically slowed. The remaining three assigned starts were refused.

| Gap timing | Requests | Weighted | Precision | Gains | Losses | Weighted minus Precision, points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | 276 | 177 | 127 | 50 | 0 | +18.12 (+13.77 to +22.83) |
| Final approach | 108 | 55 | 49 | 16 | 10 | +5.56 (−3.70 to +14.81) |

All ten losses were settling failures. On the late subset the paired interval includes zero. This supplementary comparison does not establish a cause or support a change in the controller. [Every receipt and its clock](evidence/returns.csv) remain available.

![Arrival sensitivity and the first failed criterion for each request](evidence/boundary.svg)

Of the 66 gains, 49 came on drives where Precision failed distance alone, 15 on settling failures and two on strikes. The [ordered diagnostic](../BOUNDARIES.md) puts strikes before settling. This explains why 65 Weighted failures appear under settling above while 67 drives exceeded the physical settling limits. Twenty-nine gains and four losses kept the same winner at every radius from 60 to 100 mm. Only 80 mm was scored. [Complete sensitivity counts](evidence/boundary.json) keep the same 384 requests.

## New and removed contact cases

The independent scorer checked every 2 ms solve for non-tire force over 1 N, including cases the 20 ms latch missed. The table compares Weighted against Precision. New rows show the Weighted drive. Removed rows show the Precision drive. Times are seconds from launch. The named part is the component at peak force.

| Draw and index | Change | First strike | Sampled hold | Missing from / return | Component |
| --- | --- | ---: | ---: | ---: | --- |
| Combined 12 | Added | 5.486 | 5.500 | 2.4 / 3.2 | Rear right arm |
| Combined 30 | Added | 5.412 | 5.420 | 3.0 / 3.8 | Rear right arm |
| Combined 126 | Added | 3.614 | Unseen | 5.2 / 6.0 | Rear right arm |
| Combined 147 | Added | 4.868 | 4.880 | 2.8 / 3.6 | Middle right arm |
| Combined 177 | Added | 5.168 | 5.180 | 3.6 / 4.4 | Rear left arm |
| Repeat 72 | Added | 7.518 | 7.520 | 2.6 / 3.4 | Front right arm |
| Combined 21 | Removed | 4.532 | 4.540 | 4.2 / 5.0 | Rear left arm |
| Combined 136 | Removed | 5.176 | 5.180 | 3.2 / 4.0 | Front left arm |
| Combined 157 | Removed | 3.940 | 3.940 | 5.0 / 5.8 | Rear left arm |
| Repeat 12 | Removed | 4.186 | 4.200 | 5.2 / 6.0 | Rear right arm |

The missed contact on combined 126 peaked at 62.60 simulated N before the loss began. Repeat 72 first struck during coast, after the requests went to zero at 7.2 s. Extending the score through 8.2 s caught this event. Neither event can be inferred from the accuracy of the pose estimate alone.

## Four fixed examples

Open [the offline review](evidence/review.html) locally. The examples are the first gain, loss, added strike and removed strike under the [fixed rule](../VELOCITY.md). Camera and correction clocks appear separately. Each label describes the whole run.

* **Combined 13** reached 25.36 mm from the goal with Weighted. Precision ended 36.36 mm away but reached 0.0351 m/s during the final settling window, above 0.025 m/s.
* **Combined 83** lost imagery from 5.4 s until 6.2 s while Weighted slowed by 0.105 m/s. Its displacement error fell to 1.70 mm on return. It finished 16.60 mm from the goal but exceeded the settling speed at 0.0318 m/s. Precision arrived 41.13 mm away with a peak settling speed of 0.0237 m/s.
* **Combined 12** added a rear right strike, peaking at 215.02 simulated N. The independent hold began 14 ms after first contact.
* **Combined 21** avoided a rear left strike that occurred during the Precision gap. Weighted arrived 73.35 mm from the goal.

## Physical and motion diagnostics

Counts below cover all assigned combined requests. Distance and variation summaries cover all 373 departures, including later holds and collisions. Unseen and delayed contacts compare the sampling latch with the first positive physical solve. Variation sums successive changes in side requests and averages over sides.

| Policy | Arrivals | Strikes | Later holds | Unseen | Delayed | Unsettled | Median goal mm | 95th mm | Mean variation m/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 232 | 44 | 43 | 1 | 37 | 67 | 44.96 | 1130.7 | 3.224 |
| Precision | 176 | 42 | 42 | 0 | 37 | 73 | 82.7 | 1099.76 | 3.378 |
| Direct | 239 | 43 | 42 | 1 | 37 | 70 | 38.6 | 1191.46 | 3.144 |
| Targeted native | 215 | 43 | 43 | 0 | 39 | 59 | 60.6 | 1154.1 | 3.022 |
| Incumbent | 215 | 43 | 42 | 1 | 38 | 57 | 62.25 | 1125.88 | 3.047 |

All distances below are means in millimetres. The first four measure horizontal drift relative to launch. At decisions and Final map retain the initial pose error. Off plan measures the physical distance from the timed path. The last 3.2 s exceed the original model horizon without a reset.

| Policy | 5 s | 8.2 s | First 5 s | Last 3.2 s | At decisions | Final map | Off plan at 5 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 13.50 | 11.97 | 8.42 | 13.45 | 16.51 | 20.54 | 130.91 |
| Precision | 14.52 | 12.48 | 8.97 | 14.00 | 16.74 | 20.84 | 143.57 |
| Direct | 13.62 | 12.06 | 8.20 | 13.41 | 16.22 | 20.17 | 127.58 |
| Targeted native | 40.59 | 53.44 | 19.56 | 51.71 | 31.16 | 56.38 | 132.47 |
| Incumbent | 40.80 | 53.09 | 19.08 | 52.72 | 31.43 | 55.89 | 131.46 |

The two physical generations matched for 3,760 histories from 752 requests over 480 independent base indices. Both scoring passes replayed 128,579 decisions. [Checksums](evidence/SHA256SUMS) cover the main summary and CSV. The observer never received the trajectory used for evaluation. No target computer timing, field validation or hardware authorization follows from this simulation.
