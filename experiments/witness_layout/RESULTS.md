# Two new survey positions recovered 17 missed confirmations

The [geometry search](PROTOCOL.md) moved two existing reference marks using binary visibility on earlier pilot scenes. The independent reviewer stayed unchanged. On **144 fresh matched requests**, an 8 mm shared camera error left the original layout with 41 genuine confirmations. The proposed locations raised that to **58**, with zero false confirmations for either layout. On 96 shifted requests the counts rose from **32 to 45**, also with zero false confirmations. Physical outcomes were identical across the layouts.

The extra visibility also admitted more misleading corrections under a coupled sensor fault. Deploying the geometry would require independent surveying and validation of both references and arm telemetry.

## Keep the physical ledger separate

Of 144 matched starts, 53 stayed held and 91 attempted a transfer. One stopped on obstacle contact. Of 90 settled releases, 59 finished within the requested 5 mm. The corresponding shifted numbers were 22 holds, 74 attempted and settled transfers and 47 genuine hits. A nonzero impulse affected 74 matched and 62 shifted observations. There were no wrong-tool proposals, grip losses, mechanical refusals, other transfer failures or additional contacts. All 72 non-target requests stayed held.

The primary true-confirmation effect of the locations was +11.81 percentage points [6.94, 17.36] matched and +13.54 points [6.25, 20.83] shifted. No start lost an earlier true confirmation on that comparison. The nominal effects were the same. The relocated independent reviewer withheld the reference for the one arm pose outside support. It left one matched and two shifted hits without a positive endpoint declaration. The 95% intervals use 4,000 paired resamples of full requests.

## Same motions under different sensor conditions

Entries are genuine / false confirmations, including all holds in the denominator. The rows repeat the original physical outcome and cannot be pooled as separate placements. The proposed pair changes only the two witness centers. The eight plate marks, printed imperfections, lens noise, gripper reading and actual depth data stay paired.

| Condition | Matched native | Matched relocated | Shifted native | Shifted relocated |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 41 / 0 | 58 / 0 | 32 / 0 | 45 / 0 |
| Both reported transforms shifted 8 mm | 41 / 0 | 58 / 0 | 32 / 0 | 45 / 0 |
| Shared camera shift and in-plane rotation | 41 / 0 | 58 / 0 | 32 / 0 | 45 / 0 |
| One camera shifted | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Bench tilt | 2 / 0 | 2 / 0 | 0 / 0 | 0 / 0 |
| Plate moved independently | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Plate and witnesses moved together | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 |
| Deliberately absent witness | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Turret reading biased | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coupled marker rotation and encoder bias | 1 / 5 | 1 / 6 | 1 / 2 | 1 / 3 |

With both camera frames shifted, the uncorrected reviewer confirmed zero hits and four misses matched and zero hits and one miss shifted. The corrected, relocated reviewer admitted 90 and 74 reference frames. The 95th percentile registration errors over the survey disk were 0.207 and 0.202 mm. Handle-center errors at this percentile were 0.459 and 0.328 mm. The original optical radius covered 89 of 90 matched and 74 of 74 shifted estimates. Neither conditional measurement validates physical millimetre accuracy.

**Registration accuracy and correct classifications differ.** When every mark moved together, the relocated plate, witness and plane checks without gripper evidence accepted 91 inaccurate matched frames and 74 inaccurate shifted frames. The independent gripper check reduced these to zero and one. The surviving shifted case passed despite a 12.97 mm maximum registration error. Under tilt, the proposed layout also admitted three inaccurate matched frames. Two confirmed genuine hits in the wrong coordinate system.

The deliberate coupled offset bypassed both sensor families. All 90 admitted matched frames and 74 admitted shifted frames were inaccurate by more than 1 mm. That was 25 more inaccurate admissions than the original layout matched and 24 more shifted. Each group gained one false confirmation. The change in false confirmations was +0.69 points [0.00, 2.08] and +1.04 points [0.00, 3.13]. Adding the registration margin still gave five matched and three shifted false confirmations. The [separate servo experiment](../servo_witness/PROTOCOL.md) tests whether an independent held request could veto this pattern.

## Relaxing evidence does something different

On the original geometry after the 8 mm shift, the one-common-witness control confirmed 57 matched hits and 45 shifted. Requiring additional evidence of a foreground occluder reduced those counts to 55 and 40. Neither control falsely confirmed a miss in that condition. But when a mark was deliberately removed, the first control still accepted 73 matched and 59 shifted frames. Requiring visible obstruction reduced these to two and three. Foreground in the expected location does not prove the mark still exists underneath it.

The adaptive raw branch retained 58 matched and 45 shifted nominal confirmations. It can bypass absent witnesses and admitted one inaccurate shifted frame under the common translation and rotation. The geometry intervention retained the stricter evidence requirements.

## A wrist turn cannot move a fixed lens

The native pair had at least one missing marker in 24 matched and 23 shifted windows. The relocated pair had none. Restricting the physical question to **completed releases** leaves 23 windows per group, with 44 missing single-camera detections in each. Of the 88 detections, 87 had some projected ink behind the tool head or a barrier. On these 88 detections the closest ink ray to the wrist pivot was 143.33 mm matched and 153.09 mm shifted. All 117,795 printed ink rays were beyond the conservative 130 mm distal hand envelope. A wrist-only turn with a fixed pivot cannot change those rays.

A hypothetical 50 mm horizontal camera move read one previously missing native mark in 24 matched windows, compared to zero on an extra fixed exposure. **That sole gain came from the contact stop**, with no completed release. Among actual matched releases neither view recovered a mark. In the shifted group the fixed repeat read two and the translated view three, an improvement of one observation in 23 opportunities [+4.35 points, 0.00 to 13.04]. These tests score the selected missing mark alone. They neither update the endpoint decision nor model a feasible camera actuator.

An additional [post-hoc check](OCCLUSION.md) bounded ideal world visibility for **every** direction of up to 50 mm of horizontal camera travel on the completed starts. Two of 44 missing matched eye-mark observations and nine of 44 shifted ones had a full printed square behind a single solid for every such direction. At least 511 of 1,354 black cells matched and 644 of 1,350 shifted were hidden under this bound. Both eyes of matched 122 had complete-square certificates even at 200 mm. The shifted 83 recovery had no such certificate. These are sufficient bounds on ideal geometric occlusion. They cannot predict decoder failure on a partly visible square.

## Runtime on 18 paired matched observations

Median / 95th percentile wall time in milliseconds, one host thread. Timings begin with decoded inputs and exclude camera exposure, simulation and file access. The original-layout independent controls admitted 14 of these 18 references. The new layout admitted all 18, so direct speed comparisons across layouts mix different amounts of work.

| Method | Native nominal | Native 8 mm | Relocated nominal | Relocated 8 mm |
| --- | ---: | ---: | ---: | ---: |
| Independent | 167.2 / 227.7 | 175.6 / 227.7 | 173.0 / 208.6 | 174.7 / 197.3 |
| Independent, single prefix solve | 146.4 / 176.4 | 143.6 / 204.0 | 153.2 / 181.9 | 150.3 / 184.4 |
| Independent, cached maps | 150.3 / 188.6 | 144.6 / 183.3 | 153.2 / 177.7 | 145.7 / 184.0 |
| Adaptive | 174.9 / 210.8 | 305.2 / 400.8 | 176.4 / 234.3 | 312.2 / 363.3 |
| Adaptive, single prefix solve | 150.8 / 225.8 | 153.2 / 169.5 | 148.7 / 175.0 | 156.1 / 204.9 |

Each optimized measurement matched the reference decision and selected pose. The single prefix version saved 20.25 ms of mean CPU time [16.02, 24.63] on the relocated 8 mm case. For Adaptive the decision can require two arm checks. The optimized version delays tool estimation until the measured evidence selects a reference.

## Inspect the paired images

The [replay commands](README.md#reproduce-the-study) export the following cases with exact paired capture digests.

* Matched 122 has witness 49 fully behind the tool head in both eyes. All 1,599 and 1,178 printed rays hit the head. The raw estimate was 9.622 mm. The native check withheld. The new positions let the check measure 1.633 mm against the true 1.629 mm.
* Matched 118 shows the correlated failure. Native withheld while relocated falsely confirmed 3.566 mm against the true 8.323 mm.
* Matched 70 shows a shared-marker motion. The gripper rejected a misleading 2.878 mm estimate against a true 7.070 mm.
* Matched 127 remained unreadable after the hypothetical move. Both the native fixed repeat and moved view missed witness 49. The relocated pair confirmed a true 2.920 mm hit.
* Matched 49 had its final depth sample at 1,518 ms and an obstacle contact at 1,534 ms. The additional image is a frozen optical counterfactual. There was no successful transfer or resumed motion.
* Shifted 83 had a true 0.338 mm hit. Only 18 of 1,194 printed pixels on witness 48 were obscured in the first eye. A hypothetical shift of (−35.106, 35.603) mm revealed the mark within 0.084 mm. The repeat exposure alone missed it.
