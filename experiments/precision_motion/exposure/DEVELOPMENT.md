# Development record

[Sampling and decision rules](PROTOCOL.md) · [Camera interventions](scenes.py)

The previous study's stress data established the failure mechanism. This experiment uses different simulated draws. All tuning below uses only the development population. No network is fit again. The release files for pose, scale and the older keyframe filter identify the original weights.

## Can the adaptation damage a good estimate?

Use the first four draws in each of the three strata in the generated order, twelve physical drives total. Each drive appears once per column. These are exploratory means in millimetres at five seconds, **not** independent test results.

|Reader|Clean|Glare|Sweep|Veil|Obstruction|Blank|Gap|
|---|---:|---:|---:|---:|---:|---:|---:|
|Released stack|9.09|54.75|41.34|31.03|14.67|22.58|8.71|
|Keyframe|23.29|28.59|32.06|29.57|24.32|51.79|21.09|
|Sticky keyframe|11.21|28.59|32.06|29.57|24.32|51.79|10.58|
|Unconditional local normalization|8.83|13.08|21.44|18.91|14.28|21.34|7.96|
|Always apply the dark-region weight as well|8.62|13.16|21.62|20.24|11.52|21.71|7.78|
|Condition the current pair only|9.10|12.90|20.96|20.16|12.12|8.95|8.95|
|Condition both endpoints of the direct match|8.88|12.38|21.89|20.20|11.17|8.67|8.67|

These variants used the baseline normalization from the protocol. For the additional dark-region weight, erode the Gaussian mean with a 7 × 7 square, subtract 53, divide by 32 and clamp to [0, 1]. Multiply the detail by this factor before adding 125. This reduces high-frequency evidence from very dark moving boundaries. The cost is lost contrast on some true surfaces.

The first detector used rows 16 through 79 of each lens. Flag an exposure if either lens has over 0.4% of pixels at or beyond 3 or 252, any 16 × 16 cell mean below 67 or above 165, an overall mean outside [90, 145], or a difference between lens means above 12. A standard deviation below 2 or near-rail fraction above 98.5% on either lens rejects the pair. For sticky fallback run the raw stack and keyframe reader continuously and permanently take the latter from the first flagged or rejected exposure. Unconditional normalization retains even a delivered flat pair. The adaptive methods count such an exposure as received but unusable, permitting the previous good anchor to survive.

Normalizing both endpoints of the direct match reduced a mismatch across changes in lighting. It did not always help. Under sweep, development row 35 regressed from 11.0 mm for the raw stack to 77.4 mm. The simpler unconditional normalization gave 78.4 mm. A blank interval on row 1 gave 133.8 mm for the stack, 124.8 mm for unconditional normalization and 21.2 mm for the adaptive reader. The latter matched its missing-frame replay. On the clean history 9.6% of scheduled exposures were flagged, motivating a less sensitive test.

## Local contrast at low transmission

The next eight draws per stratum (zero-based positions 4 through 11) were each replayed under the four damaged appearances. This step changed the trigger to at least three extreme 16 × 16 cells or more than 0.4% near-rail pixels in either lens. Keep the existing unusable check. Every row below except the first uses this trigger. Units are millimetres.

|Normalization|Glare|Sweep|Veil|Obstruction|Pooled mean|Pooled p95|Path|
|---|---:|---:|---:|---:|---:|---:|---:|
|Earlier paired adaptation|9.87|24.73|16.35|11.78|15.68|32.87|9.94|
|Change trigger alone|10.14|24.77|16.30|11.93|15.79|32.99|9.94|
|3 px, floor 3, scale 15|9.08|22.25|7.64|11.27|12.56|31.64|8.25|
|5 px, floor 5, scale 15|9.23|22.46|8.79|10.40|12.72|22.88|8.47|
|4 px, floor 5, scale 16 with soft limiting|9.00|23.17|11.66|11.60|13.86|29.24|8.86|
|3 px with brightness-dependent floor|9.62|22.38|8.96|11.96|13.23|30.65|8.45|
|Also taper near white|9.27|27.30|8.96|11.96|14.37|32.19|9.11|

The spatial parameter is Gaussian sigma for both local mean and high-pass energy. The soft limiter applied `30 tanh(detail / 30)`. The brightness-dependent variant multiplied the 8-count floor by `1 − 0.8 clamp((mean − 138) / 66, 0, 1)`. The additional highlight taper multiplied the weight by `clamp((254 − mean) / 25, 0, 1)`. The local dark weight remained on. Reducing the noise floor preserved weak gradients under the convex brightness mix. The broader filter had a lower p95. The synthetic veil attenuates noise along with signal, so this is a particularly favourable setting for a low floor.

## Refining the selected filter

On development positions 12 through 23 in each stratum, compare those two lower-floor variants with four nearby combinations at scale 15. Score each stratum by mean endpoint plus a quarter of its 95th percentile and half its mean path error over the four damaged views. Give low progress half the total weight and the two other strata a quarter each. The remaining eight draws per stratum are available for additional development checks.

|Sigma|Floor|Mean|p95|Path|Above 80 mm|Weighted cost|
|---:|---:|---:|---:|---:|---:|---:|
|3|3|11.85|26.32|8.52|0|22.868|
|5|5|12.54|29.05|8.92|0|24.147|
|4|3|12.18|30.90|8.62|0|23.959|
|4|1.5|12.88|29.44|9.00|1|24.747|
|5|2|13.22|25.99|9.07|1|24.949|
|3|1|12.34|27.74|8.78|1|23.403|

Use **sigma 3, floor 3, scale 15**. The 1-count floor won on mean low-progress error alone but yielded a worse uniform-control tail. The selected normalization preserved much of the veil improvement and had the lowest total cost. For a stronger ablation, include a sixth reader called `uniform` that applies this selected weighted normalization to all usable images and rejects blank frames. It complements the precommitted `always` reader with its original 8-count floor. Keep both controls and the original criteria.

## When one lens loses contrast

The remaining large errors concentrated in asymmetric sweeps. On one development drive about 70% of one lens hit the upper rail. A sequence of short matches disappeared even though useful texture was visible elsewhere. On another drive the one-second estimate missed the correct displacement by over 600 mm while the latest short estimate was within 5 mm. Small weights still pulled the trajectory off course.

Compare two adjustments on **all 96 development sweeps**, including these failures. For broad matching only, let `v` be one minus the larger near-rail fraction measured over rows 16 through 79 in the two lenses. With at least 5% near-rail pixels, rescale both images around the 125 offset by either `min(2, 1/sqrt(v))` or `min(2.5, 1/v)`. Clipped areas have little texture but count in the search's contrast denominator. This adjustment is empirical and may amplify noise. Direct refinement keeps the original normalized contrast.

Independently check one-second matches when the last five scheduled updates all have a valid consecutive short edge and at least one current lens in those updates had more than 15% near-rail pixels. Sum the short offsets in launch axes, preferring direct refinement if available. Reject the long proposals together when even the closer of its broad and available refined offsets differs from that sum by over 100 mm. Keep the real anchor and diagnostics. Never fill in a missing short edge to complete a loop.

|Broad gain|Check|Mean endpoint|p95|Maximum|Above 80 mm|Path|
|---|---|---:|---:|---:|---:|---:|
|None|No|17.20|52.50|118.88|2|10.61|
|None|Yes|15.45|37.20|118.88|1|10.08|
|Inverse square root|No|14.72|32.05|84.43|1|9.50|
|Inverse square root|Yes|13.28|28.68|48.08|0|9.04|
|Inverse fraction|No|13.77|29.09|97.20|1|9.15|
|Inverse fraction|Yes|12.68|25.35|35.65|0|8.79|

Select **inverse fraction with the consistency check**. The check removed 15 long edges. Under this combination development row 9 went from 97.20 to 20.56 mm when the check was enabled. Other drives regressed. Row 4 ended at 23.44 mm instead of 17.26 mm under the check alone. The protected subgroups each contain only 32 development sweeps. The following independent evaluation must include every drive.

## Locked choice

Use the three-cell exposure trigger, sigma 3, floor 3, scale 15, the dark-region weight, paired direct normalization, inverse-fraction broad gain and the 100 mm loop check with the released models. Keep the existing recurrent radius on adapted observations. Fit only the single global multiplier from [the specified calibration statistic](PROTOCOL.md). Do not change the choice after calibration or held replay. No development results enter the held confidence intervals.
