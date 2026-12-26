# What survived a moving patch of light?

[Reproduce the runs and inspect replays](README.md) · [Prespecified rules](PROTOCOL.md) · [Development trade-offs](DEVELOPMENT.md) · [All 126 scored groups](held.csv)

**Advance the adaptive reader to further simulation.** Under four image disturbances on low-progress drives, mean final position error fell from 51.97 mm for the released model to 12.08 mm. The tuned unconditional filter reached 15.35 mm. The adaptive approach earned its largest advantage during uneven saturation. It still made a 377 mm mistake behind a moving foreground object and produced no calibrated final radius within 80 mm. Keep the released system unchanged. None of this establishes performance on a physical vehicle.

## What was held out

The [protocol](PROTOCOL.md) preceded the new draws. The [development choice](DEVELOPMENT.md), optical transformations, solver, reader weights, scoring rules and timing design were fixed before calibration and test. Five populations of 1,024 compound motions supplied low-progress and uniformly sampled cases. Each block also had an independent ordinary sample. Development used 96 drives. A separate set of 96 drives determined only the radius multiplier. Three test blocks supplied **288 distinct held drives**.

Each drive ran for five simulated seconds with identical command, gyro and initial up-direction observations across seven matched camera histories. Only the scheduled 5 Hz stereo pairs were available to the reader. It reported horizontal position at 10 Hz on every history, including periods with no usable optical update. The labels describe interventions on original simulated images. The estimator received none of those labels. All reported position errors are in millimetres.

## Primary outcome

For each of 96 held low-progress drives, average the endpoint error across glare, sweep, veil and obstruction. Subtract the corresponding control on the **same** drive. Negative differences favor the adaptive reader. Percentile intervals use 4,000 paired bootstrap samples of whole drives within each test block. They describe variation within this simulated distribution.

|Comparison|Mean|Candidate minus control|Paired 95% interval|Improved / 96|Worse / 96|
|---|---:|---:|---:|---:|---:|
|Released|51.97|-39.89|-46.12 to -33.99|93|3|
|Keyframe|32.71|-20.63|-26.15 to -15.19|89|7|
|Switch|32.71|-20.63|-26.15 to -15.19|89|7|
|Always|18.17|-6.10|-9.84 to -2.51|71|25|
|Uniform|15.35|-3.28|-5.66 to -1.40|64|32|
|Adaptive|12.08|—|—|—|—|

**Switch** uses a keyframe reader after the first suspect exposure. It reached the same endpoint as **Keyframe** on this panel. **Always** is the predeclared simple local normalization. **Uniform** is the stronger unconditional normalization selected in development, including the dark-region weight and blank rejection. Only the adaptive reader adjusts broad-search contrast by visible area and checks one-second matches against five short edges.

The primary advantage over Uniform was 4.70, 2.57 and 2.57 mm in the three blocks. The separate uniform sample of motions showed little difference between readers (−0.37 mm, interval −1.33 to +0.50). The ordinary group difference was −0.70 mm (−1.65 to −0.01). These secondary comparisons are descriptive. The 96 low-progress cases include 32 losses to Uniform on the four-view average.

## Conditions and tails

Each row covers 96 drives. The six reader columns give mean endpoint error. The last three give the adaptive 95th percentile, worst endpoint and count above 80 mm. [The accompanying CSV](held.csv) includes every reader's tails, all-step and between-camera means, and maximum error at any step.

|Motions|Condition|Released|Keyframe|Switch|Always|Uniform|Adaptive|p95|Worst|>80|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Low progress|Clean|7.90|21.55|9.84|7.61|7.74|8.02|14.61|17.59|0|
|Low progress|Glare|59.64|23.83|23.83|10.89|10.51|10.50|20.74|35.22|0|
|Low progress|Sweep|82.66|55.86|55.86|37.22|26.89|13.91|37.75|49.29|0|
|Low progress|Veil|46.32|24.48|24.48|11.53|8.26|8.32|16.52|22.61|0|
|Low progress|Obstruction|19.24|26.66|26.66|13.05|15.77|15.56|21.47|377.44|1|
|Low progress|Blank|71.80|132.12|132.12|69.20|8.32|8.42|17.13|20.75|0|
|Low progress|Gap|8.22|75.82|19.32|8.27|8.32|8.42|17.13|20.75|0|
|Uniform sample|Clean|7.75|28.33|9.98|7.29|7.28|7.37|13.76|20.12|0|
|Uniform sample|Glare|53.51|28.55|28.55|13.41|10.79|10.94|23.15|34.86|0|
|Uniform sample|Sweep|51.55|40.02|40.02|18.43|17.31|14.89|38.60|109.40|1|
|Uniform sample|Veil|48.37|29.67|29.67|14.64|8.42|9.29|20.62|33.09|0|
|Uniform sample|Obstruction|19.07|32.62|32.62|14.84|11.51|11.45|22.99|31.30|0|
|Uniform sample|Blank|17.27|42.86|42.86|15.81|7.77|8.03|16.72|21.59|0|
|Uniform sample|Gap|8.55|30.52|10.97|7.93|7.77|8.03|16.72|21.59|0|
|Ordinary|Clean|5.62|17.41|6.61|5.35|5.58|5.52|11.20|18.63|0|
|Ordinary|Glare|66.78|19.27|19.27|9.03|7.48|7.86|15.72|29.86|0|
|Ordinary|Sweep|41.94|21.60|21.60|11.88|13.38|9.90|23.37|30.58|0|
|Ordinary|Veil|40.24|17.77|17.77|12.70|6.38|6.39|15.73|24.51|0|
|Ordinary|Obstruction|12.75|18.77|18.77|10.36|8.31|8.62|17.87|27.95|0|
|Ordinary|Blank|8.53|18.49|18.49|8.25|6.18|6.22|13.85|21.68|0|
|Ordinary|Gap|6.28|17.46|7.56|6.08|6.18|6.22|13.85|21.68|0|

The adaptive reader lost to Uniform on the mean low-progress veil error and to Always under low-progress obstruction. All unchanged-camera mean endpoint and path increases versus Released were under the prespecified 2 mm limit. Even so, 679 of the 7,488 unchanged stereo pairs, including launch, triggered the exposure check. Clean behavior can change.

The four disturbed conditions below exclude clean, blank and gap. Each group contains 384 paired histories. Path error is the mean over all 50 steps.

|Group|Released clean path|Adaptive clean path|Released damaged path|Adaptive damaged path|Released damaged >80|Adaptive damaged >80|
|---|---:|---:|---:|---:|---:|---:|
|Low progress|6.80|6.81|29.67|9.15|66|1|
|Uniform sample|5.86|5.67|25.51|7.92|43|1|
|Ordinary|3.98|3.86|23.97|5.23|49|0|

Across the 1,152 disturbed histories, endpoints above 80 mm fell from 158 to 2 and endpoints above 200 mm from 9 to 1. The remaining extreme miss was a **new failure** in obstruction. Within those four disturbances the worst individual adaptive step reached 421.40 mm on a low-progress drive and 314.86 mm in the uniform sample. Endpoint-only comparisons can hide large transient errors.

Held B row 8 under obstruction had a 23.52 mm released endpoint and a 377.44 mm adaptive endpoint. Uniform also missed by 377.44 mm. At 2.8 s the adaptive error was 405.20 mm against a recalibrated radius of 331.98 mm. At five seconds the radius was 294.14 mm and still missed. The visual update remained accepted with no clipping trigger. Held C row 55 in the sweep ended at 109.40 mm with Adaptive, versus 74.16 mm with Released and 41.11 mm with Uniform. Its original radius was 68.60 mm at the endpoint. Its recalibrated radius covered that miss.

For the opposite outcome see B row 18 in the sweep. The largest measured disagreement on the long-match check accompanied a change from 437.17 mm to 22.98 mm. The [offline review](README.md#review-paired-stereo-and-errors-offline) includes that example and the B row 8 regression. These examples were chosen after scoring. Export either retained failure using the same [run directory](README.md#reproduce-from-the-repository-root).

```bash
python -m precision_motion.exposure.example "$run" b 8 obstruction "$run/obstruction-loss.npz"
python -m precision_motion.exposure.example "$run" c 55 sweep "$run/sweep-loss.npz"
```

## When did the reader refuse evidence?

* On 28,800 scheduled updates in the four disturbed views, 28,799 supplied visual updates. One sweep update lacked support. Withdrawing an unreliable long match can still leave a short update available.
* The long-match check rejected 78 of 7,653 eligible proposals on 32 unique drives. Uneven saturation accounted for 77, fixed glare for one. No long-match check ran under obstruction or veiling. The clipping trigger cannot protect against every independently moving object.
* The blank condition delivered 1,152 white pairs and all were marked unusable. The matched gap condition withheld 1,152 pairs, all marked absent. The adaptive positions and original recurrent radii were identical in these two replays. No unscheduled image was substituted. Motion continued to be estimated.

The **largest transient error in any condition** was 613.74 mm at 4.1 s on held A row 23 after loss of usable stereo. The adaptive reader ended at 17.13 mm on that same history. Reproduce with `a 23 blank` and `a 23 gap` in the example command. A good final estimate cannot establish reliable tracking through an outage.

## Can the radius be trusted?

The released model supplies a recurrent radius. Adapted uses that estimator on the new observations. Recalibrated multiplies the adapted radius by 3.3440. On 32 independent calibration drives per group the rank rule reached the **maximum** of each group's worst error-to-radius ratio. The low-progress maximum set the common scale. The other maxima were 0.8769 and 0.7610.

Coverage requires every step in all seven histories for one drive to lie within its radius. Each group has 33,600 steps. A narrow radius is at most 80 mm. A miss is an error above 80 mm at such a step.

|Group|Radius|Covered / 96|Mean radius|Narrow steps|Misses|Drives with misses|
|---|---:|---:|---:|---:|---:|---:|
|Low progress|Released|18|90.05|22,689|781|62|
|Low progress|Adapted|92|80.55|26,449|3|1|
|Low progress|Recalibrated|95|269.36|3,556|0|0|
|Uniform sample|Released|29|78.53|24,207|332|38|
|Uniform sample|Adapted|94|66.63|28,899|5|1|
|Uniform sample|Recalibrated|96|222.80|3,560|0|0|
|Ordinary|Released|29|53.20|28,377|610|45|
|Ordinary|Adapted|96|42.09|31,799|0|0|
|Ordinary|Recalibrated|96|140.76|7,111|0|0|

The unadjusted adaptive radius covered 282 of 288 entire drives, up from 76. Eight of its 87,147 narrow steps exceeded 80 mm on two drives. Recalibration covered 287 entire drives, with zero misses in 14,227 narrow steps. **Zero of 2,016 final estimates had a recalibrated radius within 80 mm.** This offers no usable fine endpoint assurance. The measurement is empirical and depends on this simulator and the prescribed mixture of failures.

## Single-thread latency

The timing subset contains 18 drives, two from each group and held block. All seven views yield 126 five-second histories per reader in each order. After a warm-up the first reader rotates for each history. The second pass reverses the order on the same inputs. Both passes include initialization and all 50 updates. Camera steps include scheduled blank and missing observations. Rendering, file I/O, model loading and scoring are outside the timer. Each reader computes its own visual evidence. Only Released and Adaptive also estimate uncertainty.

On a shared arm64 host using Python 3.11.15 and OpenCV 4.11.0, each numerical library had one worker. All positions and both radius streams matched the archived results exactly in both orders. All times are measured milliseconds, shown in first / reversed order.

|Reader|Median replay A / B|Camera median|Camera p95|Camera p99|Slowest camera|Between p95|
|---|---:|---:|---:|---:|---:|---:|
|Released|310.22 / 299.38|11.07 / 11.04|19.53 / 19.29|27.28 / 26.05|51.91 / 53.44|1.01 / 0.98|
|Keyframe|205.01 / 207.78|7.45 / 7.63|13.57 / 13.61|17.47 / 16.82|37.16 / 30.14|0.66 / 0.67|
|Switch|313.47 / 314.58|11.28 / 11.27|19.46 / 19.39|25.60 / 24.61|37.82 / 41.97|0.83 / 0.83|
|Always|307.94 / 310.11|11.21 / 11.13|19.34 / 18.59|25.09 / 23.97|46.22 / 35.61|0.77 / 0.77|
|Uniform|308.76 / 306.47|11.45 / 11.37|19.18 / 19.32|24.87 / 26.56|43.07 / 44.94|0.79 / 0.79|
|Adaptive|304.70 / 314.84|11.43 / 11.47|19.46 / 19.51|24.32 / 26.07|49.78 / 53.72|0.97 / 0.97|

The median cost of a whole adaptive replay changed by −5.53 / +15.46 ms against Released. Keyframe was cheaper in both orders. A shared laptop's maxima can include scheduling delays. This benchmark gives no hardware deadline.

## Earlier diagnostic

The [earlier glare experiment](../glare.py) exposed this issue. Eleven of these already scored low-progress failures informed the pilot. This additional 384-motion check is retrospective and excluded from every held result above. The same sensor bytes were reconstructed and checked against the earlier normal and glare digests. The first five distance columns are means. The last three columns describe glare endpoints.

|Group|Motions|Released clean|Adaptive clean|Released glare|Keyframe glare|Adaptive glare|Adaptive p95|Released >80|Adaptive >80|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Low progress|96|7.53|7.35|60.06|25.57|9.62|18.89|25|0|
|Uniform sample|96|7.64|7.67|52.45|30.40|11.13|20.52|19|0|
|Ordinary|192|5.32|5.25|60.59|20.97|7.63|16.86|53|0|

## Reproduction record

The independently repeated scoring pass verified the exact calibration and results files. The display regenerates and checks selected motions and exposure digests. Timing rows depend on the host. Exact archived identities also depend on code, software versions and the compiled solver.

|File|SHA-256|
|---|---|
|calibration.json|`13327f504f18100c01543c9549c361f2bf2d447c2fbda9fb75b2487c84d73961`|
|results.json|`699f74da51a32f622c67f1c92a7805b57ce980f9a30299e173d47569908ca591`|
|historical.json|`dd9b4aaf07f61361a72ddac173b8ea50297d82282f5196a7fb8a7c06c84ef973`|
|held.csv|`158c26d4f85f0fd51828ae8694b2df9b3e314eebfd1ef0cbf6baadf63e5f78a3`|
