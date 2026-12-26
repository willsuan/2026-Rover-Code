# Does conditioning the pixels help another stereo camera?

[Prior simulated failure](../../precision_motion/exposure/RESULTS.md) · [Camera-only reference](../trails/PROTOCOL.md) · [Reduced detector](../trails/TUNING.md)

Test an exposure-recovery mechanism on **previously studied** stereo data. This is an offline transfer experiment. The original source is the [University of Toronto Devon Island traverse dataset](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), described by P. T. Furgale, P. Carle, J. Enright and T. D. Barfoot, *The Devon Island Rover Navigation Dataset*, International Journal of Robotics Research, 2012. The camera is on a pushcart. Replaying this rig cannot validate CU vehicle motion or the simulated command and gyro estimator.

Only the image conditioning idea transfers. Keep all tracking, stereo calibration, subpixel depth, failure handling and four-interval pose estimation in the fixed reduced [Trails reader](../trails/scale.py). Give every method the same camera timestamps. Never synthesize motion signals or tune a trajectory scale. Retain results even if illumination correction hurts performance. This archive is for local research use. Do not distribute pictures, transformed frames or individual tracks.

## Scope and order

1. Use section **22** for all exploration. Keep the untouched frames. Develop paired brightness disturbances on the original clock without labels in the reader. Include a moving glare that clips, asymmetric corruption of the two eyes, and a broad veil that changes contrast without new saturation. No motion, geometry or timing changes. These are artificial interventions on recorded imagery. They are not documented weather events.
2. Use sections **08 and 21** only for unchanged-camera loss and timestamp checks after selection. Preserve the same discontinuities. A camera gap means no motion through the interval. Keep absent, explicitly rejected, and malformed observations distinct in additional synthetic unit tests.
3. Commit exact interventions, pixel methods, source identity checks, development results, selection and evaluator before opening **12 and 20** for this experiment. Replay every 512 × 384 stereo exposure in those two complete sections. Keep all other routes closed. The sections and original results have appeared in earlier work. The new comparison is a locked retrospective test on those two routes.
4. The recorded raw reader must reproduce the pre-existing reduced-reader outputs exactly on unchanged frames. Bind each stream to the same camera and code. Validate the recorded archives, exposure order, received-view digest and prediction digest. Seal all selected methods on the evaluation routes before loading position or attitude references. Fail checks on any identity mismatch.

## Readers

* Raw uses the fixed reader directly.
* Uniform applies the [simulated study's weighted local transform](../../precision_motion/exposure/optics.py) independently to every received lens, without a quality gate.
* Include contrast-limited adaptive histogram equalization (CLAHE) as the conventional baseline. Choose settings on 22 and report all comparisons.
* Adaptive may inspect current and preceding pixels. Test broad additive illumination removal, noise-aware contrast normalization and detection of deteriorating evidence. Choose one method before the locked replays. The reader has no survey, pristine counterpart, route identity, disturbance labels, known fault periods or future images. The camera model and feature/pose code are identical across methods.

## Scores

Use the original 3D chord comparison from [Trails](../trails/measure.py), with the first recorded point at least 1, 5, 10 or 25 m along the survey. Every window crossing a missing estimate remains unsupported. Overlapping windows are correlated. Count them descriptively and report each route, with no independent-frame significance claim.

The primary statistic is the fraction of all possible **10 m windows** with a continuous camera chain and no more than **100 mm** absolute chord error. A missing window counts as unsuccessful. The threshold is 1% of the nominal span and is a diagnostic convention. Report supported counts and the median, 95th percentile and worst error on supported windows, including paired common windows. Show accepted interval counts, reset counts, longest chain, retries, largest step-length error and horizontal endpoint error with only the measured initial orientation. Clearly distinguish partial prefixes. Do not fit alignment, resample clocks or derive a new launch attitude after a gap.

Advance to another offline transfer test only if all criteria below hold.

* On both unchanged sections preserve every originally accepted interval. Permit at most 2 mm increase in median and p95 10 m error, 10 mm increase in p95 25 m error and horizontal endpoint increase of the larger of 0.25 m or 5% of the original error.
* On each evaluation section give all three artificial disturbances equal weight. Require higher primary success than Raw and Uniform. Require no more than 1 percentage point lower success than the conventional baseline. No individual disturbance may lose more than 2 percentage points against Raw on either section.
* Retain the known timestamp gaps, include any added rejections and identify any increased frequency of accepted step-length errors above 200 mm. Do not pass a reader that introduces a new accepted step-length error above 1 m.

Measure single-thread CPU cost separately on equal inputs in both method orders. Use four equally spaced clips of 16 intervals per route on sections 12 and 20 in all four conditions. Include reader initialization, pixel checks, transformations, recovery, estimation and observation bookkeeping. Exclude archive decoding and artificial disturbance generation. Require repeatable output digests on the timing clips. Timings are descriptive. No outcome changes the released camera reader.
