# Development on a single route

[Study design](PROTOCOL.md) · [Reader](reader.py) · [Controlled disturbances](faults.py)

All choices here use section **22** only. The original camera archive has 433 stereo pairs and 432 intervals. Its unchanged reduced reader reproduced the earlier complete observation digest `5fe72fb2b241141df2f27532fbebdd1d8506ab3b60180f56002f6ce98ff5347b`. There were 349 possible 10 m windows. Results on these overlapping windows are exploratory.

## A direct transfer fails

The earlier simulated reader suppressed detail in very dark regions to avoid following a moving foreground object. On this cart, the dark regions can contain valid ground. The same transformation at 512 × 384 reduced the original 313 successful windows to 225, and lost one interval. Under the artificial unequal exposure, it produced **no complete 10 m window**. Raw retained 144 complete windows. Of those 105 were within 100 mm.

Use a centre band of rows 144 through 319 in both lenses. Bright sky elsewhere causes false alarms on the cart. The mean intensity difference between lenses never exceeded nine counts on the original development frames. Detect strong disagreement using more than 31 counts. Compare several ways of scaling visible detail, with a second branch for shared low contrast. The reader receives no intervention flag.

## Exploratory alternatives

Cells report **successful 10 m windows · accepted intervals · p95 absolute 10 m error in mm**. The p95 includes connected windows only. A blank dash is an untested cell or an unavailable percentile. A shorter test can look better by dropping hard spans.


|Filter|Glare|Unequal exposure|Veil|
|---|---:|---:|---:|
|Raw|282 · 432 · 146.2|105 · 405 · 210.4|307 · 432 · 119.7|
|Simulated normalization|175 · 432 · 165.1|0 · 275 · —|217 · 432 · 155.9|
|CLAHE|263 · 432 · 171.0|249 · 431 · 191.4|311 · 432 · 115.5|
|Affine, 38|288 · 432 · 152.0|231 · 429 · 196.8|311 · 432 · 112.6|
|Local RMS, 18 / 35|268 · 432 · 209.6|281 · 432 · 144.3|302 · 432 · 121.9|
|Mask before RMS, 9 / 35|246 · 432 · 187.0|262 · 432 · 158.5|298 · 432 · 117.7|
|Wider energy, 21 / 35|274 · 432 · 170.7|285 · 432 · 140.8|310 · 432 · 117.4|
|Wider energy, 12 / 34|—|280 · 432 · 142.3|—|
|Wider energy, 32 / 36|—|284 · 432 · 146.2|—|
|Retain 15% of illumination, 18 / 35|—|286 · 432 · 146.0|—|
|Fine detail gain, 24 / 11|—|285 · 432 · 147.9|—|
|Bounded local gain, 24 / 30|278 · 432 · 151.5|292 · 432 · 146.3|307 · 432 · 117.6|
|Reduce gain near clipping, 18 / 32|—|284 · 432 · 148.2|—|
|Local RMS, 30 / 35|—|273 · 432 · 154.1|—|
|Retain 60% of illumination, 24 / 30|257 · 432 · 159.2|—|301 · 432 · 121.5|
|Add 40% of detail|262 · 431 · 180.4|—|317 · 432 · 111.6|
|Global detail gain, 12|290 · 431 · 152.2|—|314 · 432 · 113.7|
|Affine, 30|266 · 431 · 131.4|—|317 · 432 · 113.0|
|Narrower trigger with detail boost|279 · 432 · 159.2|—|318 · 432 · 109.5|
|Narrower trigger with affine|—|—|313 · 432 · 112.7|
|Triggered CLAHE|—|252 · 431 · 191.0|—|

The first three rows are fixed controls. The subsequent filters used a broad trigger on either eye's centre band. The trigger fired on more than 0.6% of pixels at or above 252, standard deviation below 22, mean outside 83–158 or more than 31 counts between means. It fired on zero of the 433 original pairs, 284 with glare, 312 under unequal exposure and 302 with a veil. Parameters separated by a slash are smoothing width in pixels and target contrast in intensity counts.

* Affine recentres the image about 125 and scales the centre-band standard deviation to the indicated target, with gain at most 5. Simple local RMS divides the detail by its smoothed RMS with a two-count floor in quadrature. The wider energy variant smooths detail power at twice the illumination scale. The two illumination-retaining variants add part of the smoothed image back.
* The masked variant omits saturated pixels before smoothing, and attenuates regions with less than full support. The clipping variant attenuates gain according to the smoothed fraction of nonsaturated neighbours. Both were weaker on unequal exposure than bounded local gain.
* Fine detail gain uses a 2.2-pixel Gaussian high pass to estimate local contrast from absolute deviation. Global detail gain uses a single absolute deviation per eye after excluding saturated pixels. A high gain can change which points appear at each feature scale.
* The narrower trigger pilots use a standard deviation below 22 and a brighter eye mean above 155 to select a 40% detail boost or the 38-count affine correction. A separate affine branch for common clipping above 5% with both means above 175 did worse than Raw on glare.

## Locked reader and extra controls

The selected local filter recovered all 432 intervals in unequal exposure, including the 27 losses for Raw. Use that filter **only** above the 31-count disagreement threshold. For a bright, weak-contrast pair, choose the narrower trigger and detail boost. Also require both eyes to have under 0.6% near-white pixels for this boost. Shared clipping alone had mixed effects across corrections. Keep the input unchanged in that case.

This selects by development behavior, including continuity, over several alternatives. None of these choices is supported by an independent physical rig. Keep conventional CLAHE fixed at clip limit 2 and 8 × 6 tiles. Add two secondary controls to the four planned readers. Local uses the wider normalization on every pair. Switch uses the same detector as Adaptive and delegates every triggered pair to CLAHE. Retain the original decision rules against Raw, Uniform and CLAHE. The extra comparisons can still argue against using the selected method.

## Full selected comparison

|Condition|Possible|Raw|Uniform|CLAHE|Local|Switch|Adaptive|
|---|---:|---:|---:|---:|---:|---:|---:|
|Recorded|349|313|225|302|297|313|313|
|Glare|349|282|175|263|276|282|282|
|Unequal exposure|349|105|0|249|289|252|292|
|Veil|349|307|217|311|301|313|318|
|Three disturbances|1047|694 (66.3%)|392 (37.4%)|823 (78.6%)|866 (82.7%)|847 (80.9%)|892 (85.2%)|

The table counts continuous 10 m windows within 100 mm of the surveyed chord. The reader passed all 433 original pairs and all 433 common-glare pairs through unchanged. It normalized 312 pairs with unequal exposure and boosted detail on 249 veil pairs. On the 144 unequal-exposure windows comparable to Raw, p95 dropped from 210.4 to 167.4 mm. The adaptive p95 over all 349 connected windows was 146.3 mm. Four previously successful windows became unsuccessful.

Under the veil, three previously successful windows became unsuccessful and horizontal error at the end of the complete section went from 0.71 to 0.98 m. Shared glare saw no improvement. A good chord can coexist with heading drift. Compare the locked routes independently and retain all counts and errors.

The selected development summary reproduced byte for byte on repeated scoring. Its SHA-256 is `ef2ced3400207b35176acefb852555f9102dc4550b7fca36e0ef598fb68b4e54`. Keep all settings fixed before the loss checks and locked evaluation.
