# Filter design before fitting

[Measurements](DATA.md) · [Decision](PROTOCOL.md)

Each pair of camera times constrains a difference in the position error of the command and gyro estimate. For each of the two possible start times, retain the broad two-eye spectral translation and a direct refinement. The latter minimizes robust brightness residuals for both eyes in both directions. It shares one translation and exposure gain, removes vertical and exposure directions before describing lateral precision, and can use a temporary plane estimated from stereo. The refinement may be wrong even when residuals are small.

## Causal offsets

1. Emit the local request and rate estimate every 100 ms. The image schedule is fixed at the launch and each 200 ms boundary. Use at most the previous delivered pair within 1.2 s and the distinct pair one second earlier. The current yaw comes only from the gyro.
2. At an image boundary mix five positions. Carry the previous offset plus a short extrapolation, or start at one of the two past offsets and add the displacement correction from one of the two estimators. Give absent proposals zero weight. A learned residual, when enabled, is bounded by 2 mm times the fraction of the weight given to camera proposals. Keep all past outputs intact.
3. Predict at most **one** future 200 ms interval of unmodeled displacement. Use only a valid recent two-slot observation, blend its broad and direct measurements and scale the resulting vector by a gate between zero and one. Limit its pre-gate length to 160 mm. Apply half at the intervening step. At the next boundary a camera proposal replaces that prediction according to its weight. If no measurement arrives, retain the predicted change and zero the next extrapolation. This differs from the earlier zero-order hold during a loss. It cannot introduce motion from an entirely blind start.
4. In the stacked variant the earlier frozen 5 Hz network is an extra expert. Its gains are redistributed over the same prior and two coarse constraints. Its own bounded residual is weighted by its contribution. Limit the combined added residual by the larger 4 mm visual bound. The earlier model received no additional labels. It originally trained on a subset of the same fit records. Test the benefit of this dependency rather than assuming it is useful.

## Controls and fit

Use the original command and gyro estimate, frozen lower-rate model and original 10 Hz observers as external comparisons. Within the new model compare a grid of strong-match rules. Vary the longer constraint contribution over 0, 0.1, 0.35 and 1. Use zero or 0.75 for the one-interval motion prediction. Compare using all available refinements with accepting only small, well-conditioned refinements. Use the broad match for a rejected direct refinement.

Compare a feed-forward gate, a GRU gate, recurrence with the bounded residual, and a stacked residual gate. Include matched ablations without extrapolation and without refinement. For the latter, strip all refinement evidence, plane features, loop signals from refined edges and refined candidates before standardization. Mask unavailable measurements and never feed group names, appearance labels, simulated quantities, indices, held scores or wheel rates. A loop compares one long edge with five consecutive short ones only when every constituent edge is available.

Fit on full drives, minimizing smoothed horizontal errors along the path and at the end, including a penalty for large excursions. Learn through the lower triangular offset recursion. Use CPU AdamW, gradient clipping and a cosine step schedule. Train each variant for 40 epochs and repeat in a new process. Use the independent numerical reader for export checks. Compare its per-update implementation to the batched trajectory calculation including every blind, dropped and intermittent case.

## Selection

Use the same development objective to choose the epoch, deterministic rule and deployment candidate. For each group average corresponding views per physical motion before computing mean endpoint distance + 0.5 × mean path distance + 0.20 × 95th percentile endpoint distance. Mix the resulting values with weights 28% low-progress, 25% ordinary, 15% uniform, 15% low-progress outages, 12% perturbed mounts and 5% mixed. Add 1.5 times any excess of ordinary mean endpoint distance over 9.5 mm. Prefer the earlier entry in the case of an exact tie. Use the [independent test criteria](PROTOCOL.md) only after the choice is sealed. Report the cost of all components the selected reader actually requires.
