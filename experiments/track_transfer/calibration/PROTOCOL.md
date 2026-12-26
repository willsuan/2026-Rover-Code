# How far off could the next two seconds be?

This is a **retrospective** extension. The original [primary results](../RESULTS.md) are already known. The locked model's 90% radii covered 63–69% of the gravel windows. This protocol precedes the delayed replay, but these same recordings cannot become fresh held data again. Any improvement merits a new drive. An error circle is not obstacle clearance, a controller limit or a safety certificate.

## Question

Can we estimate the 90th percentile of the selected teacher's two-second horizontal error *before* the end of a proposed drive? Freeze every original model and proposed command. Use the [original development lock](../selection.json), [comparison](../RESULTS.md) and the selected model's saved errors only. No later tuning on gravel or nominal grass. Do not feed radii back into trajectory generation. Reset the monitor at each recording.

## Timing and treatment

Issue one radius per eligible original running window, in increasing order within each file. At issue the monitor may see the preceding history, proposed command, disagreement between the three seeds and difference in predicted endpoints between teacher and fitted response. It may learn from **earlier** errors, using their original issued radii. Exclude any measurement whose capture **plus** reporting delay is at or after issue. Decide by the original integer timestamps, never the ordering of filenames or a nominal sample rate. The first measured two-second endpoint arrives after at least two seconds of driving up to sampling tolerance. Allow another 500 ms for processing by default. Never bridge a file boundary.

Test two additional seconds of processing, complete loss of scoring feedback, accepting just every fourth earlier endpoint (same stride phase in each file) and accepting just every fourth with two additional seconds of processing. For a separate stress comparison reuse the original silently frozen yaw-rate inputs and the frozen-run output scores, with independent endpoint feedback. A known bad pose must not double as a trustworthy label. No learning from unsupported modes or substituted plans. These are simulated delivery conditions on real records. They do not prove access to trustworthy feedback on a robot.

## Estimators

1. Keep the original fixed and disagreement-scaled radii unchanged.
2. A simple delayed threshold update starts at the original fixed radius. For each received endpoint, add 50 mm times (the **original** miss indicator minus 0.10). Bound radii between 20 mm and 2 m. Inspired by [online quantile tracking](https://arxiv.org/abs/2307.16895). This is a clipped scalar update with delayed labels, without integral or derivative terms.
3. Compare a rolling empirical 90th percentile of the last 32 reported errors with four initial unit pseudo-observations. Use the same rule on ratios to the original disagreement radius.
4. Estimate a conditional radius on the 727 development windows with a convex, nonnegative linear quantile regression. Use fixed engineering scales. Include a 20 mm floor, speed and yaw demand, command changes, recent lateral motion, off-axis inertial activity, yaw inconsistency, observed velocity changes, seed disagreement and teacher departure from the fitted response. Verify on development by leaving out whole files. Fit the final coefficients on development only. Use both the unadjusted radius and its rolling ratio.
5. The primary exploratory method is the conditional radius with the rolling ratio. The ratio is computed on the **issued base** before any adjustment. Clip the multiplicative correction to [0.5, 4] and radius to [20 mm, 2 m]. Preserve the prior until at least one usable score arrives. Keep the other methods regardless of results.

Only the timestamps control delivery. Counters and file identities never enter the forecast. The 32-observation memory trades response time against noisy percentiles. At the nominal stride a 2.5 s wait misses about five intervening windows. See [adaptive inference with delayed feedback](https://arxiv.org/abs/2609.07251) for a different algorithm. Here overlapping windows, dependent measurements, model selection on development, warm starts, clipping and delays preclude distribution-free coverage claims.

## Evaluation

Report coverage, mean and p95 radius, mean positive excess beyond the circle, and one-sided 0.90 quantile loss in millimetres. For distance `d` and issued radius `q` use `0.9 max(0, d-q) + 0.1 max(0, q-d)`. A giant circle carries a cost. Also report cold starts with no usable label, late windows after at least 16 labels, steady and changing commands, and misses larger than 100 mm beyond the issued circle. Bootstrap paired loss differences over files with the [existing estimator](../assessment.py), 4,000 repetitions. Record the worst per-file coverage.

Compare the primary method with the original scaled radius and the simple rolling raw radius. Require 87–93% observed coverage on **each** of grass and gravel and lower mean loss than **both** controls on **each** before recommending that method over those simpler controls in a new study. A secondary winner cannot erase a failure. Always report the uncertainty in the loss differences. No candidate here is authorized to set clearances or issue commands.
