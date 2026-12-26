# A camera can change without the placement changing

**The earlier matched result survived rerendering.** On the [registered comparison](PROTOCOL.md), the scaled optical interval plus slide evidence again confirmed 151 genuine placements and zero misses in 384 mixed-force starts. Localization errors and some individual decisions changed. This check reuses the original starts. It supplies no new independent hardware evidence.

## What changed in the simulated image

On 38 final camera views from 19 separate development scenes, the bulk and scalar calls disagreed on 1,922 of 972,800 rays. The bulk result was farther than the first analytic box hit in all 1,922 cases. The per-ray call returned the gripper bridge 1,242 times, the handle 515 times, the head 138 times and the stem 27 times on those rays. For all 952,494 rays reporting a box, the scalar result agreed with the independent oriented-box intersections to within 3.8 × 10⁻¹⁵ m. This checks the simulated box geometry. It says nothing about a physical depth sensor's accuracy.

Every observed mixed-force burst changed. Of 52,719,733 jointly observable or validity-changing matched samples, 103,826 differed in validity or by over 1 mm. Among the 240 matched bursts with paired pose estimates, the median center displacement between renderers was 0.005 mm. The 95th percentile was 0.603 mm and the largest was 1.427 mm. In shifted imagery the corresponding values were 0.005, 0.659 and 1.198 mm on 160 estimates, with 79,751 qualifying changes in 39,114,654 samples.

The paired change in mean error to the true center was −0.074 mm [−0.099, −0.051] matched and −0.096 mm [−0.131, −0.065] shifted. The 95th percentile dropped from 0.642 to 0.367 mm matched and 0.702 to 0.276 mm shifted. These changes measure the effect of the simulation path on the same estimator. The detector benefits from geometry matching the simulation.

## What changed in the diagnosis

The [mixed-force ledger](../release_mixture/RESULTS.md) still contains 143 matched holds, one obstacle contact and 240 settled transfers with 160 real hits. The shifted 192 requests include 32 holds and 160 settled transfers with 101 real hits. Both groups had zero wrong-tool proposals, mechanical refusals, lost grips and other transfer failures. All 72 non-targets remained held. Each cell below shows true / false confirmations on the entire group, with slide evidence included.

| Condition and method | Original bulk | Scalar, original limits | Scalar, refitted limits |
| --- | ---: | ---: | ---: |
| Matched pre-grip point | 160 / 57 | 160 / 57 | 160 / 57 |
| Matched optical point | 158 / 0 | 158 / 0 | 158 / 0 |
| Matched fixed radius | 148 / 0 | 147 / 0 | 148 / 0 |
| Matched scaled radius | 151 / 0 | 151 / 0 | 151 / 0 |
| Matched table residuals at 5/6 | 157 / 0 | 157 / 0 | 158 / 0 |
| Matched shaft residuals at 5/6 | 157 / 0 | 158 / 0 | 158 / 0 |
| Shifted pre-grip point | 101 / 47 | 101 / 47 | 101 / 47 |
| Shifted optical point | 101 / 1 | 101 / 1 | 101 / 1 |
| Shifted fixed radius | 93 / 0 | 95 / 0 | 95 / 0 |
| Shifted scaled radius | 97 / 0 | 97 / 0 | 99 / 0 |
| Shifted table residuals at 5/6 | 99 / 1 | 99 / 0 | 100 / 1 |
| Shifted shaft residuals at 5/6 | 99 / 1 | 99 / 1 | 100 / 1 |

Holding calibration fixed changed neither true nor false scaled confirmations in any matched start. The paired difference in both counts was zero and all 4,000 resamples were zero. The shifted group gained one and lost one true confirmation, a net change of 0.00 percentage points [−1.56, 1.56]. Refitting the scaled radius on the original 96 separate calibration starts yielded two more true shifted confirmations than the original bulk path, +1.04 points [0.00, 2.60]. Zero false confirmations in these replays cannot establish zero risk.

The [refit](scalar.json) used the same rank of 63 across 65 eligible calibration starts. The fixed radius fell from 1.038 to 0.986 mm and the multiplier from 0.962 to 0.724. The scaled radius covered 232, 240 and 239 of the 240 available matched centers across the three columns. The shifted counts were 157, 160 and 160 out of 160. A tighter radius was not uniformly better. The separate [gripper cross-check](../release_reference/RESULTS.md) retained the original thresholds.

## Earlier controlled interventions

On the [first optical study](../optical_release/RESULTS.md) all three columns retained the same scaled confirmation totals. There were 84 true and zero false on the 144 matched settled starts, 65 true and zero false on the 96 shifted settled starts and zero confirmations after each group’s strong pulse. Of 89 matched paired fits, a shared 8 mm camera shift still left zero true centers covered. Just one real hit was confirmed. One shifted camera or the missing second eye yielded no paired confirmations. All 72 non-target requests stayed held.

The 24-start interruption subsets also retained their conclusions. The 16 matched and 19 shifted low-friction stops had no optical signal. With the gripper held closed, the optical interval alone falsely confirmed 13 and 17 transfers. Slide evidence rejected all 35. The unchanged physical records remain the independent source for custody, stop and contact status.

## Stable and fragile examples

Run the [paired exporter](README.md#rebuild-the-observations) to inspect the original decisions and exact scalar-rendered captures.

* Optical matched 126 stays confirmed before the pulse and outside afterward. Its measured distances change from 0.381 and 26.666 mm to 0.385 and 26.659 mm. True distances are 0.363 and 26.686 mm.
* Optical matched 4 stays misleading after both transforms move. The wrong estimate changes from 9.311 to 8.728 mm against a true 0.757 mm. Matched 112 remains ambiguous. Matched 0 still stops before delivery and matched 2 still has unconfirmed jaw opening.
* Mixed matched 25 stays stopped on contact. Matched 0 remains outside. Matched 52 is a true 4.994 mm hit with an ambiguous interval. Matched 232 remains a genuine 4.925 mm hit recovered by the shaft score at 5/6.
* **Mixed appearance 67 remains a false shaft confirmation.** Its actual distance was 5.002212 mm, only 0.002212 mm past the simulated boundary. The original reading was 4.731 ± 0.459 mm. The scalar reading was 4.923 ± 0.357 mm with the original limits or ± 0.269 mm after refitting. Every scaled interval was ambiguous. The shaft score was 0.938, 0.854 and 0.931. The table-axis score fell below 5/6 only in the middle column. A few micrometres here distinguish numerical labels in simulation. They have no demonstrated physical significance.
