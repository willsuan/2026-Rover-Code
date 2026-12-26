# Five consecutive missing right images

The [main comparison](PROTOCOL.md) reveals each target before starting the next interval. This separate stress test never reveals a missing right exposure to the predictor. It was designed after seeing the section 20 single-exposure result. It is exploratory, with no additional fitting or independent test claim.

Take a fresh stereo pair at offsets 0, 64, 128 and so on from each section start. Keep only anchors with five subsequent timestamps. Use the same trained temporal filter. Both estimates start with exactly the same one measured depth field. Do not carry a map from earlier anchors.

* **Direct** estimates motion from the anchor left to the current left. It can attempt again after a refusal.
* **Chained** tracks one left-to-left interval at a time. Compose those transforms and project the original measured map to the new optical frames. The previous projected left depth supplies the scale for the next PnP step. Do not measure new stereo, feed back synthesized values, or chain through a lost step. At the first missing image the two methods are identical.

Both use the original pair for historical appearance. They stop after five exposures or 3 s from the anchor. Retain every requested age in the denominator. On an unsupported pixel, refused estimate or expired window, carry the anchor right pixel and count its error. Report whole-image error, observed coverage and refusal counts per age. Include the comparison with carrying the original right and copying the current left. Report by age, since successive intervals are correlated.

The motion checks were selected for short increments. The longer direct baseline can fail their translation or rotation limits even when left tracking is otherwise possible. The chained estimate compounds errors. Never infer an available obstacle measurement from a plausible image.
