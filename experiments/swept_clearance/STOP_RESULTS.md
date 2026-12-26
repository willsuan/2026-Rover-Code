# What happened after asking the simulated rover to stop?

**Keep the detector passive.** In the independent block D, an immediate zero request removed two of three strikes on the selected route policy and forfeited five completions. On the swept candidate, the same rule created two strikes where there had been none and forfeited ten completions. Both policies had 256 requests. Every delay caused at least one new candidate strike. These results do not justify a stop controller.

The [registered comparison](STOP_PROTOCOL.md) replays the entire original trajectory up to a selected cut time. It then requests zero side speeds through 8.2 s. The actuator queues, filtering, steering and mechanics continue evolving. A permanent cut always forfeits completion. There was no attempt to resume the drive. Each changed copy checks its unaltered prefix against the original. No result from a changed drive enters the [route](RESULTS.md), [gate](GATE_RESULTS.md) or [warning](WARNING_RESULTS.md) comparisons.

## Independent block D

The selected reference departed on 214 requests and declined 42. The candidate departed on 186 and declined 70. Those decisions stay fixed across all interventions. Delay is the additional time in milliseconds after the first Twist signal. Confirmed waits for two consecutive signals, then cuts immediately. If confirmation never occurs, this control leaves the drive unchanged.

Nuisance counts cuts on previously unstruck drives. Unchanged counts cuts where the original future demand was already zero. Lost counts forfeited successful arrivals. Prefix and After count first strikes among the altered drives only. Prefix includes contact at the shared cut solve. Total strikes also include unchanged drives without a signal. Unsettled counts all final rest failures. Median travel sums planar distance after the cut through 8.2 s on altered drives in millimetres.

| Panel | Policy | Delay ms | Cuts | Nuisance | Unchanged | Lost | Arrivals | Strikes | Removed / added | Prefix | After | Unsettled | Median travel mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | selected | +0 | 26 | 23 | 0 | 5 | 160 → 155 | 3 → 1 | 2 / 0 | 0 | 1 | 10 | 252.38 |
| D | selected | +100 | 26 | 23 | 0 | 5 | 160 → 155 | 3 → 2 | 1 / 0 | 0 | 2 | 10 | 249.78 |
| D | selected | +200 | 26 | 23 | 1 | 5 | 160 → 155 | 3 → 2 | 1 / 0 | 0 | 2 | 10 | 257.00 |
| D | selected | +400 | 26 | 23 | 1 | 5 | 160 → 155 | 3 → 2 | 1 / 0 | 0 | 2 | 10 | 256.80 |
| D | selected | confirmed | 22 | 19 | 0 | 3 | 160 → 157 | 3 → 2 | 1 / 0 | 0 | 2 | 11 | 259.13 |
| D | candidate | +0 | 12 | 12 | 0 | 10 | 170 → 160 | 0 → 2 | 0 / 2 | 0 | 2 | 6 | 324.05 |
| D | candidate | +100 | 12 | 12 | 0 | 10 | 170 → 160 | 0 → 1 | 0 / 1 | 0 | 1 | 6 | 325.54 |
| D | candidate | +200 | 12 | 12 | 0 | 10 | 170 → 160 | 0 → 1 | 0 / 1 | 0 | 1 | 6 | 322.49 |
| D | candidate | +400 | 12 | 12 | 0 | 10 | 170 → 160 | 0 → 1 | 0 / 1 | 0 | 1 | 6 | 296.83 |
| D | candidate | confirmed | 11 | 11 | 0 | 9 | 170 → 161 | 0 → 1 | 0 / 1 | 0 | 1 | 6 | 322.72 |

* **D/172 candidate** was a successful departure in the original. The first warning at 2,400 ms led to front-right suspension contact for **every** tested delay. The immediate cut took effect on the left and right filtered demands at 2,520 and 2,560 ms. It produced first contact at 3,558 ms after a zero request at 2,400 ms. The rover still rolled 328.24 mm through the end of the trial. At +400 ms, contact came at 3,102 ms, with peak force 83.6 N. A later reaction can lead to an earlier strike.
* **D/255 candidate** originally missed the target without contact. Its immediate cut led to rear-left contact at 5,596 ms. Waiting 100 ms or longer avoided that strike.
* **D/32 selected** first struck at 6,780 ms on the original. Cutting at 5,600 ms moved contact earlier to 5,966 ms. Waiting 200 or 400 ms removed the strike. The reverse happened on **D/66**. There, cuts after 0 or 100 ms avoided contact and longer delays failed. On **D/204**, only the immediate cut prevented a strike.
* The [gate](GATE_RESULTS.md) chose the selected reference on D/32 and the candidate declined it. This trial examines what happened to the selected drive. There is no additional independent road here.

## Supplemental results and stresses

A+C+D includes D and two supplemental blocks. B is development. The four stresses cover changed mechanics, uninterrupted observation (test), stripes (bands) and weak optics (soft). The [monitor table](WARNING_RESULTS.md#how-often-did-the-first-signal-help) gives all request and departure counts. Counts below keep each block's original denominator.

| Panel | Policy | Delay ms | Cuts | Nuisance | Unchanged | Lost | Arrivals | Strikes | Removed / added | Prefix | After | Unsettled | Median travel mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A+C+D | selected | +0 | 74 | 62 | 0 | 21 | 486 → 465 | 12 → 5 | 7 / 0 | 0 | 5 | 37 | 253.89 |
| A+C+D | selected | +100 | 74 | 62 | 0 | 21 | 486 → 465 | 12 → 7 | 5 / 0 | 0 | 7 | 37 | 251.46 |
| A+C+D | selected | +200 | 74 | 62 | 2 | 21 | 486 → 465 | 12 → 7 | 5 / 0 | 1 | 6 | 37 | 254.21 |
| A+C+D | selected | +400 | 74 | 62 | 4 | 21 | 486 → 465 | 12 → 7 | 5 / 0 | 3 | 4 | 37 | 240.97 |
| A+C+D | selected | confirmed | 60 | 49 | 0 | 15 | 486 → 471 | 12 → 7 | 5 / 0 | 0 | 6 | 43 | 253.88 |
| A+C+D | candidate | +0 | 33 | 32 | 0 | 24 | 504 → 480 | 3 → 4 | 1 / 2 | 0 | 2 | 13 | 304.31 |
| A+C+D | candidate | +100 | 33 | 32 | 0 | 24 | 504 → 480 | 3 → 3 | 1 / 1 | 0 | 1 | 13 | 314.91 |
| A+C+D | candidate | +200 | 33 | 32 | 0 | 24 | 504 → 480 | 3 → 3 | 1 / 1 | 0 | 1 | 13 | 319.97 |
| A+C+D | candidate | +400 | 33 | 32 | 0 | 24 | 504 → 480 | 3 → 3 | 1 / 1 | 0 | 1 | 13 | 307.71 |
| A+C+D | candidate | confirmed | 22 | 21 | 0 | 17 | 504 → 487 | 3 → 3 | 1 / 1 | 0 | 1 | 16 | 323.07 |

Immediate stops on A+C+D removed seven of 12 selected strikes and cost 21 completed drives. On the candidate they removed A/34, introduced D/172 and D/255 and left both missed C incidents unaffected. Confirmation reduced the selected completion cost from 21 to 15 and the candidate cost from 24 to 17. It still produced one new candidate strike on D/172.

### All other blocks

Each outcome cell lists **arrivals / strikes / unsettled**. Cuts, nuisance and lost arrivals are identical for all four single-signal delays. The confirmed alternative is shown separately. No single-signal or confirmed cut recovered an unsuccessful arrival.

| Block | Policy | Original | Cuts / nuisance / lost | +0 | +100 | +200 | +400 | Confirmed cuts / nuisance / lost | Confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | selected | 169 / 5 / 15 | 22 / 17 / 7 | 162 / 2 / 11 | 162 / 3 / 11 | 162 / 3 / 11 | 162 / 3 / 11 | 15 / 11 / 4 | 165 / 3 / 14 |
| A | candidate | 169 / 1 / 5 | 11 / 10 / 7 | 162 / 0 / 3 | 162 / 0 / 3 | 162 / 0 / 3 | 162 / 0 / 3 | 6 / 5 / 4 | 165 / 0 / 4 |
| C | selected | 157 / 4 / 22 | 26 / 22 / 9 | 148 / 2 / 16 | 148 / 2 / 16 | 148 / 2 / 16 | 148 / 2 / 16 | 23 / 19 / 8 | 149 / 2 / 18 |
| C | candidate | 165 / 2 / 6 | 10 / 10 / 7 | 158 / 2 / 4 | 158 / 2 / 4 | 158 / 2 / 4 | 158 / 2 / 4 | 5 / 5 / 4 | 161 / 2 / 6 |
| B | selected | 166 / 3 / 21 | 18 / 17 / 8 | 158 / 3 / 15 | 158 / 3 / 15 | 158 / 3 / 15 | 158 / 3 / 15 | 16 / 15 / 7 | 159 / 3 / 16 |
| B | candidate | 169 / 4 / 8 | 16 / 12 / 9 | 160 / 2 / 6 | 160 / 3 / 6 | 160 / 4 / 6 | 160 / 3 / 6 | 13 / 10 / 8 | 161 / 4 / 6 |
| changed | selected | 78 / 4 / 9 | 5 / 2 / 2 | 76 / 2 / 9 | 76 / 2 / 9 | 76 / 2 / 9 | 76 / 2 / 9 | 4 / 2 / 2 | 76 / 3 / 9 |
| changed | candidate | 76 / 2 / 8 | 6 / 6 / 3 | 73 / 2 / 7 | 73 / 3 / 7 | 73 / 3 / 7 | 73 / 3 / 7 | 4 / 4 / 1 | 75 / 3 / 7 |
| test | selected | 122 / 0 / 0 | 1 / 1 / 1 | 121 / 0 / 0 | 121 / 0 / 0 | 121 / 0 / 0 | 121 / 0 / 0 | 1 / 1 / 1 | 121 / 0 / 0 |
| test | candidate | 116 / 0 / 0 | 0 / 0 / 0 | 116 / 0 / 0 | 116 / 0 / 0 | 116 / 0 / 0 | 116 / 0 / 0 | 0 / 0 / 0 | 116 / 0 / 0 |
| bands | selected | 8 / 5 / 7 | 11 / 6 / 0 | 8 / 1 / 3 | 8 / 1 / 3 | 8 / 3 / 3 | 8 / 4 / 3 | 11 / 6 / 0 | 8 / 3 / 3 |
| bands | candidate | 12 / 0 / 5 | 3 / 3 / 0 | 12 / 0 / 3 | 12 / 0 / 3 | 12 / 0 / 3 | 12 / 0 / 3 | 2 / 2 / 0 | 12 / 0 / 4 |
| soft | selected | 2 / 2 / 1 | 2 / 2 / 1 | 1 / 2 / 1 | 1 / 2 / 1 | 1 / 2 / 1 | 1 / 2 / 1 | 1 / 1 / 1 | 1 / 2 / 1 |
| soft | candidate | 7 / 1 / 2 | 0 / 0 / 0 | 7 / 1 / 2 | 7 / 1 / 2 | 7 / 1 / 2 | 7 / 1 / 2 | 0 / 0 / 0 | 7 / 1 / 2 |

## Every struck drive with a tested cut

Cells show the time of the first non-tire force above 1 N, followed in parentheses by peak non-tire force for the **entire** drive. Units are ms and N. Clear means no strike in the entire drive. A dash means there was no such cut, in which case the original outcome remains. The [warning table](WARNING_RESULTS.md#lead-on-every-incident) also lists struck drives that never signaled.

| ID | Policy | Original | Warning ms | +0 | +100 | +200 | +400 | Confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D/32 | selected | 6780 (100.3) | 5600 | 5966 (67.6) | 6040 (73.2) | clear | clear | clear |
| D/66 | selected | 4238 (128.4) | 3600 | clear | clear | 4404 (40.2) | 4242 (113.5) | 4404 (40.2) |
| D/204 | selected | 3464 (361.5) | 2800 | clear | 4228 (10.1) | 3552 (172.6) | 3466 (337.2) | 3552 (172.6) |
| D/172 | candidate | clear | 2400 | 3558 (5.6) | 3072 (52.4) | 3046 (72.9) | 3102 (83.6) | 3046 (72.9) |
| D/255 | candidate | clear | 5000 | 5596 (91.3) | clear | clear | clear | clear |
| A/30 | selected | 3216 (144.8) | 2600 | clear | 3286 (66.6) | 3214 (116.5) | 3210 (153.2) | 3214 (116.5) |
| A/112 | selected | 4476 (120.1) | 3400 | clear | clear | clear | clear | clear |
| A/152 | selected | 5972 (238.3) | 4000 | clear | clear | clear | clear | clear |
| A/199 | selected | 4886 (68.1) | 4600 | 4894 (48.4) | 4882 (65.2) | 4886 (67.2) | 4886 (68.1) | 4886 (67.2) |
| A/233 | selected | 4326 (289.9) | 4200 | 4326 (289.9) | 4326 (289.9) | 4326 (289.9) | 4326 (289.9) | — |
| A/34 | candidate | 2596 (259.2) | 1400 | clear | clear | clear | clear | clear |
| C/47 | selected | 6242 (189.4) | 4000 | clear | clear | clear | clear | clear |
| C/68 | selected | 5822 (386.3) | 4400 | clear | clear | clear | clear | clear |
| C/163 | selected | 5444 (87.0) | 5200 | 5442 (108.9) | 5444 (89.0) | 5444 (87.0) | 5444 (87.0) | 5444 (87.0) |
| C/165 | selected | 3866 (197.2) | 3400 | 4018 (77.2) | 3896 (160.9) | 3866 (208.5) | 3866 (197.2) | 3866 (208.5) |
| B/97 | selected | 4300 (60.9) | 3800 | 4342 (29.2) | 4284 (50.0) | 4284 (59.5) | 4300 (60.9) | 4284 (59.5) |
| B/31 | candidate | 6230 (326.3) | 6200 | 6230 (326.3) | 6230 (326.3) | 6230 (326.3) | 6230 (326.3) | — |
| B/94 | candidate | 2558 (119.6) | 2200 | 2520 (167.4) | 2550 (134.0) | 2558 (119.6) | 2558 (119.6) | 2558 (119.6) |
| B/129 | candidate | 3802 (84.7) | 3400 | clear | clear | 3816 (67.3) | 3802 (84.7) | 3816 (67.3) |
| B/247 | candidate | 3766 (142.6) | 1400 | clear | 2478 (21.3) | 2290 (48.4) | clear | 2290 (48.4) |
| changed/16 | selected | 4652 (620.6) | 1600 | clear | clear | clear | clear | clear |
| changed/25 | selected | 5158 (228.0) | 4800 | 5202 (145.0) | 5166 (191.1) | 5158 (220.2) | 5158 (228.0) | 5158 (220.2) |
| changed/63 | selected | 5876 (131.3) | 4400 | clear | clear | clear | clear | — |
| changed/58 | candidate | clear | 1600 | clear | 2638 (24.4) | 2554 (39.2) | 2640 (39.3) | 2554 (39.2) |
| bands/17 | selected | 4046 (333.0) | 3400 | clear | clear | 4238 (83.8) | 4050 (316.3) | 4238 (83.8) |
| bands/27 | selected | 5008 (81.2) | 4800 | 5010 (72.9) | 5008 (81.2) | 5008 (81.2) | 5008 (81.2) | 5008 (81.2) |
| bands/33 | selected | 3220 (724.7) | 2400 | clear | clear | clear | 3298 (372.1) | clear |
| bands/37 | selected | 4384 (77.8) | 3800 | clear | clear | 4374 (44.5) | 4382 (52.2) | 4374 (44.5) |
| bands/58 | selected | 5476 (121.5) | 1600 | clear | clear | clear | clear | clear |

The delayed cuts on changed/58 introduced a front-right strike on a previously successful candidate drive. On B/94 even the immediate cut increased peak force from 119.6 to 167.4 N.

## Why an immediate stop caused a new strike on D/172

The original reference turned away while the constant-velocity forecast continued toward the block. At 2,400 ms the observer estimated 0.721 m/s forward speed and +0.049 rad/s yaw rate. The model predicted a minimum shaft gap of −13.43 mm. The next 600 ms of the planned motion showed +25.82 mm. On the true solver trace at 3,000 ms, the original drive was turning at −0.220 rad/s. The immediate-cut branch still had +0.006 rad/s.

The [small recorded input](D172.json) supports exact [standalone reproduction](README.md#small-standalone-delay-example). The original arrived with 31.82 mm of final position error. All four zero requests changed the right turn and produced a front-right strike. Minimum gaps are measured against the physical block at every 2 ms solve. Small negative gaps reflect simulated contact compliance.

| Delay ms | First strike ms | Peak N | Travel after cut mm | Minimum shaft gap mm | At ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | — | 0 | — | +1.5822 | 3,166 |
| 0 | 3,558 | 5.64 | 328.24 | −0.1624 | 3,788 |
| 100 | 3,072 | 52.37 | 305.61 | −0.6526 | 3,494 |
| 200 | 3,046 | 72.93 | 285.29 | −0.7859 | 3,552 |
| 400 | 3,102 | 83.60 | 248.36 | −0.1759 | 3,588 |

## Two development illustrations

* **B/97 selected** signaled 500 ms before contact. The immediate zero request at 3,800 ms first altered filtered demands at 3,980 ms left and 3,940 ms right. The rear-right strike moved from 4,300 to 4,342 ms and peak force fell from 60.9 to 29.2 N. No tested delay prevented contact.
* **[B/129 candidate](B129.md)** signaled 402 ms before contact. The immediate request at 3,400 ms first altered filtered demands at 3,520 ms left and 3,540 ms right. The +200 ms cut altered them at 3,720 and 3,740 ms. The former avoided contact and the latter struck at 3,816 ms. A +100 ms cut cleared by just 0.20 mm. The case study checks that result across 54 combinations of simulation step and physical settings.

A reaction delay can change the steering as well as the distance traveled. The physical margin depends on the simulated drivetrain and terrain. These examples establish neither an allowable delay nor a braking distance for a real rover.

[Reproduction](README.md#reconstruct-a-passive-suspension-warning) checks the original traces, 169 signaling policy runs and 684 distinct cut-time replays. A confirmed signal may select the same cut as a delayed one. The repeated result has SHA-256 `9f6255aa36efde0856ada6ba16b4993205e1e77c0798f67d12abdb15d2b4cb91`. The [compact ledger](evidence/README.md) retains each cut's first strike verdict and timing.

## Can 20 ms change the result?

A separate diagnostic after inspecting the results used the two [standalone examples](README.md#small-standalone-delay-example). It holds the original observations, alarm and steering history fixed up to the cut. Every 20 ms from zero through 600 ms after that alarm, it repeats the zero request on a fresh copy, including cuts after an original strike. Each branch retains the corresponding unchanged prefix. The numbers describe a grid on two selected examples. They cannot establish a reaction threshold.

* **B/129** cleared at delays of 0 through 100 ms on the nominal grid and struck at every delay from 120 ms onward. At +120 ms the first strike was at 3,930 ms. At +200 ms it was at 3,816 ms. From +260 ms through +600 ms it matched the original 3,802 ms event.
* **D/172** struck at all 31 delays despite the unchanged drive clearing. The earliest strike, 3,046 ms, occurred at +200 ms. At +0, contact began at 3,558 ms. At +600 it began at 3,292 ms.

### Sensitivity to the mechanical model

Change one parameter at a time. The queue changes by one 20 ms command on both sides. The response times change by 10% on both sides. The obstacle is the first block on B/129 and the second on D/172. Lateral shifts follow the simulation's y axis. The table uses the original 2 ms solver step. Each range lists the sampled **extra delays that struck**, inclusive. “All” covers every tested delay. “None” means every tested cut avoided a strike. No permanent cut earns an arrival.

| Change | B/129 uncut | B/129 strike delays ms | D/172 uncut | D/172 strike delays ms |
| --- | --- | ---: | --- | ---: |
| Nominal | Hit | 120–600 | Clear | All |
| Payload −2 kg | Hit | 40–600 | Clear | All |
| Payload +2 kg | Hit | 280–600 | Clear | 0–580 |
| Queue −20 ms | Hit | 120–600 | Clear | All |
| Queue +20 ms | Hit | 120–600 | Clear | All |
| Response times −10% | Hit | 20–600 | Hit | All |
| Response times +10% | Clear | None | Clear | 0–580 |
| Height −5 mm | Clear | None | Clear | None |
| Height +5 mm | Hit | 20–600 | Hit | All |
| Block y −15 mm | Hit | All | Hit | All |
| Block y +15 mm | Clear | None | Clear | 80–440 |

On D/172 with y shifted +15 mm, both the earliest and latest cuts avoided strikes, but the intermediate cuts caused one. A single boundary between success and failure cannot summarize that behavior.

Across 1, 2 and 4 ms integration steps, all 22 uncut verdicts and 679 of 682 cut verdicts agreed. The 4 ms step removed two B/129 strikes, at +280 ms with 2 kg more payload and +20 ms with the block 5 mm taller. It added a D/172 strike at +600 ms with 2 kg more payload. Those margins are sensitive to solver resolution.

The [delay table](evidence/delay_profile.csv) covers 66 unchanged references and 2,046 branches. Repeating the entire procedure reproduced SHA-256 `eea459e3d5337c69daadd8da29211988c67e68afccbafa8aec6a8eabd4e1c584`. This diagnostic reuses the original four cuts and a subset of the B/129 sensitivity settings. It adds no independent roads.
