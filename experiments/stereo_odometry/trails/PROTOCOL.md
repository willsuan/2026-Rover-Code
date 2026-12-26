# Keep stereo tracks through a turn

[Earlier rolling estimator](../window/README.md) · [Motion and gap rules](../window/stream.py)

The existing readout uses 1,150 gradient descriptors and two horizontal patch searches, then fits poses and landmarks in a four-interval window. On an earlier laptop run its optimized path took about 98 ms per interval at the median and still exceeded 100 ms frequently. Sparse optical flow alone has also accepted large, wrong translations. This experiment asks whether a small population of persistent tracks can keep the precision of the full search and leave more time for the rest of the system.

## Scope

One fixed, rectified camera pair. Pixels, calibration, timestamps and the available prefix are estimator inputs. Never load reference positions or orientations into a deployed reader. Estimate correspondence, refine with the same stereo geometry and run the same point-sparse window as the optimized reference. Match the clock checks, the handling of adjacent missing frames, the no-motion-through-gaps rule and the independent geometric tests. Measure any descriptor fallback and all its costs. Preserve exact subpixel identities and their disparities across the shared image. Avoid interpreting a repeated detector point with a new value as a continued landmark.

## Data before fitting

Use the original [University of Toronto Devon Island rover traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). Credit P. T. Furgale, P. Carle, J. Enright and T. D. Barfoot, *The Devon Island Rover Navigation Dataset*, International Journal of Robotics Research, 2012. These observations are from a research pushcart. Keep all imagery local and outside the film.

* Use sections 22, 21 and 08 for development. Try alternate front ends, point budgets, conditioning and optional learned scoring here. Archive the tested candidates and reasons for rejecting them. An existing comparison on sections 20 and 12 has already been seen. Retain them only as retrospective checks after selection.
* Reserve two previously unused traverses, **04** (frames 10208–12265) and **18** (43419–45112). These choices separate the test sections from the development sections and limit storage. Record archive hashes on acquisition. Do not inspect images or scores for these two until the settings and code have been committed. Keep the same 512 × 384 calibration, start orientation convention and GPS comparison. No interpolation or ground-truth registration of the estimates.
* Estimate an optional single metric multiplier on the development routes only. Compute the median ratio of measured to estimated 10 m chord length on each section, then take the median of those three numbers. Use the corresponding calibration for each method. Report both unchanged and calibrated outputs. This is a diagnosis of scale bias on this rig, never a generic CU correction. Freeze the number before the reserved test and forbid a separate gain per test section. Do not use it to satisfy the primary accuracy or speed requirements.
* Keep procedural stereo separate. A test with synthetic depth can reveal a defect but cannot replace a traverse.

## Evaluation

Replay the entire camera history on each route. Quantify paired 10 m chord errors on matching windows. Use the first recorded sample at least 10 m along the reference path. Also report 1, 5 and 25 m windows, 3D and horizontal prefix endpoint errors using only the surveyed start orientation, coverage, reset times, largest step error, distribution of landmarks and the longest accepted chain. Never accumulate motion across missing data. When a trace is interrupted, label the endpoint as partial. Overlapping windows are correlated. Report paired descriptive statistics and the individual sections.

On each new section require the following for recommending a change to the offline estimator.

1. Preserve every accepted reference interval and add no rejection at an available timestamp. Keep every expected clock gap. No disguised reference substitution.
2. With the original physical calibration, keep both median and 95th percentile 10 m errors within **2 mm** of the reference, and improve at least one of the two on each section. Do not increase 25 m 95th percentile error by more than 10 mm. Keep horizontal endpoint error on continuous sections within the larger of 0.25 m or 5% of the reference error. Call out any large single-step mistake.
3. Compare streaming times on identical clips in both orders. Use all five historical sections as well as the two new sections. Choose four equally spaced runs of 16 successive intervals per route as in [the earlier timing test](../window/timing.py). Include initialization on the first image, one CPU thread per numerical library, reader validation, feature acquisition, any recovery, pose extraction, refinement and bookkeeping. Keep file decoding and scoring outside each interval. Check exact outputs in a second pass. Require at least a 15% reduction in overall median interval time in each order, a lower 95th percentile, and fewer 100 ms misses. Give individual pass counts, maximum and distribution by route.

Require all gates for the tested choice. Publish adverse outcomes and timing failures. A pass only motivates follow-up on a different physical rig. None of these timings or route errors validates a steering policy.
