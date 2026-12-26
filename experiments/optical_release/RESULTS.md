# The jaws and cameras catch different failures

A gripper can open successfully while the load ends up in the wrong place. A camera can also see the tool in exactly the right place while the fingers remain closed. On this stationary virtual bench, checking both signals rejected examples of both failures. The strongest remaining weakness is a common error in the two cameras' reference to the receiving surface.

[Registered comparison](PROTOCOL.md) · [Post-transfer reader](README.md) · [Checksums](SHA256SUMS) · [Rerendered observations](../release_render/RESULTS.md)

These original measurements used bulk ray casting. The later paired check found discrepancies on some box surfaces, changed some measured distances and preserved the main confirmation counts.

## What actually happened

The projected camera-only planner proposed 89 transfers on 144 matched starts and 72 on 96 shifted starts. All proposed transfers verified under the independent mechanical witness. There were 55 and 24 earlier holds, zero incorrect-object proposals, mechanical refusals, unintended contacts, grip losses or other failures in these ordinary runs. The additional 72 non-targets were all held. Post-release camera evidence was unavailable on earlier holds.

The same verified state and slide targets produced two separate 400 ms observations. In the settled case, the actual handle center finished within 5 mm on **85 matched and 65 shifted starts**. All 161 verified loads remained supported and settled with no new contact incidents. The deliberately strong 4 N pulse moved every challenged load outside the circle. The earlier custody ledger stayed verified. No result here estimates how often such a force occurs in competition.

Each cell below is **true / false confirmations**. The denominator is the full group, including original holds. A refusal or ambiguous decision never counts as confirmation.

| Control | Matched settled, 144 | Matched pulse, 144 | Shifted settled, 96 | Shifted pulse, 96 |
| --- | ---: | ---: | ---: | ---: |
| Gripper slides only | 85 / 4 | 0 / 89 | 65 / 7 | 0 / 72 |
| Slides and prior point forecast | 85 / 0 | 0 / 85 | 65 / 0 | 0 / 65 |
| Slides and prior forecast interval | 83 / 0 | 0 / 83 | 65 / 0 | 0 / 65 |
| First camera point | 85 / 0 | 0 / 1 | 65 / 0 | 0 / 0 |
| Two-camera point | 85 / 0 | 0 / 0 | 65 / 0 | 0 / 0 |
| Two-camera interval | 84 / 0 | 0 / 0 | 65 / 0 | 0 / 0 |
| Slides and two-camera point | 85 / 0 | 0 / 0 | 65 / 0 | 0 / 0 |
| Slides and fixed optical margin | 83 / 0 | 0 / 0 | 65 / 0 | 0 / 0 |
| Slides and scaled optical margin | 84 / 0 | 0 / 0 | 65 / 0 | 0 / 0 |

The primary matched pulse comparison reduced false confirmations by **61.81 percentage points** [53.47, 69.44] against slides alone. The scaled optical margin reported 86 outside and three ambiguous among the 89 challenged transfers. It reduced false confirmations by 59.03 points [50.69, 66.67] versus slides with the prior point forecast. On shifted pulse starts it rejected all 72 as outside, a 75.00 point reduction [65.63, 83.33] against slides alone.

This pulse comparison contains **no genuine hits to preserve**. Refusing everything would also avoid all false confirmations in that condition. On undisturbed matched starts the combined margin removed four false confirmations, a reduction of 2.78 points [0.69, 5.56], while withholding one real hit as ambiguous, a change of −0.69 points [−2.08, 0.00]. Shifted settled starts lost no real hits and removed seven false confirmations, a reduction of 7.29 points [2.08, 12.50]. The prior point forecast and the optical point test both performed well in the absence of a disturbance. The 95% intervals use 4,000 same-start paired resamples.

## A position can be right while a transfer is wrong

The separate interruption tests used the first 24 starts per target group. Eight matched and five shifted starts were already held. The remaining 16 and 19 shared the exact measured lift prefix with their nominal transfers.

- Low friction triggered an `unconfirmed_load` stop on every challenged transfer. The receiving observer had no optical signal in all 35. There was no reported `lost_grip` event in this intervention, no new unintended contact and no subsequent verified release.
- Keeping the gripper closed produced 16 and 19 `release_unconfirmed` stops. The two-camera interval alone falsely confirmed **13/16 matched and 17/19 shifted** challenged transfers. Adding the jaw check rejected every one. On the matched group one view lacked support, leaving 15 paired estimates. All 19 shifted cases produced a paired estimate.

Camera location on a stopped branch describes only the final observed controller samples. No motion resumed after a stop. The estimate has no authority to overturn the independent mechanical refusal.

## What the second camera and geometry contribute

Mean planar localization error in millimetres, conditional on an available estimate. Each method below produced 89 estimates per matched condition and 72 per shifted condition. The held appearance change mostly affects the original grip decision. The post-release observer uses only simulated range.

| Localization | Matched settled | Matched pulse | Shifted settled | Shifted pulse |
| --- | ---: | ---: | ---: | ---: |
| Raster at 32 mm top plane | 2.200 | 2.157 | 2.191 | 2.129 |
| Raster at 23 mm midpoint | 0.863 | 0.853 | 0.897 | 0.976 |
| First camera edge fit | 0.348 | 0.306 | 0.211 | 0.238 |
| Joint edge fit | 0.242 | 0.225 | 0.173 | 0.198 |
| Joint edge fit with agreement | 0.242 | 0.225 | 0.173 | 0.198 |

Against the midpoint raster, the matched settled edge fit reduced mean error by 0.621 mm [0.545, 0.700]. Compared with the independent first-eye edge fit, the reduction was 0.106 mm [0.049, 0.167]. The shifted settled difference from one eye was 0.038 mm [−0.017, 0.090]. The pair check retained all ordinary joint fits in this sample. Its benefit appeared in the disagreement tests below.

The prior [synthetic calibration](limits.json) used 65 eligible starts from 96 separate attempts. The 63rd ordered worst error gave a 1.038 mm fixed radius. The same rank of worst scaled errors gave a multiplier of 0.962. On both available observations per start, fixed and scaled radii each covered 88/89 matched and 71/72 shifted starts. Per observation, fixed covered 89/89 matched settled and 88/89 matched pulse. Scaled covered 88/89 and 89/89 respectively. Both covered 71/72 shifted settled and 72/72 shifted pulse. Mean scaled radii were 0.632, 0.630, 0.580 and 0.608 mm in table order. The solver knows the same idealized solid geometry used to generate the depth. These numbers do not imply submillimetre accuracy on a physical tool.

## When both cameras are wrong together

Apply each separate change to the 89 measured settled matched transfers. Leave the 55 earlier holds unchanged.

| Reported camera change | Paired locations | Scaled circles covering true center | Genuine 5 mm confirmations |
| --- | ---: | ---: | ---: |
| Unchanged | 89 | 88 | 84 |
| One transform translated by 8 mm | 0 | unavailable | 0 |
| Both translated together by 8 mm | 89 | 0 | 1 |
| Second camera missing | 0 | unavailable | 0 |

One moved transform caused 89 disagreements. Removing one camera caused 87 missing-support outcomes and two ambiguous fits. A shared transform shift passed the eye comparison every time. It moved 83 genuine hits to outside and one to ambiguous. Agreement cannot recover a wrong common origin. The physical reference must be checked independently.

## Cost and selected replays

On 24 measured matched starts, one warm host thread processed the complete jaw and two-camera review in median / 95th percentile **154 / 184 ms CPU** and **163 / 200 ms wall time**. Optical alone took 158 / 179 ms CPU, with run-to-run variation. Slides alone took 0.018 / 0.039 ms CPU. These clocks start at decoded arrays and exclude exposure time, the 300 ms prior hold, additional observation, physics and file access.

The [example exporter](demo.py) records the complete measured branches. The distances below are in millimetres.

- Matched 126 moves from an actual 0.363 to 26.686 after the pulse. The measured camera distances are 0.381 and 26.666. The slides stay open.
- Matched 2 with stuck jaws has a camera estimate of 0.851 and a 0.424 radius. The apparent success is rejected by the jaw evidence and independent witness.
- Matched 4 remains 0.757 from the goal. One incorrect transform produces disagreement. Two equally wrong transforms report 9.311 with a 0.987 radius.
- Matched 112 is a real 4.938 hit. The camera estimates 4.900 with a 0.343 radius, so the interval overlaps the boundary.
- Matched 0 with low friction stops well before the receiving area. The observer correctly reports no signal.
