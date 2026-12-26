# Do common lighting changes explain overconfident imagined cameras?

[Original experiment](PROTOCOL.md) · [First development result](SELECTION.md)

Eight learned samples enclosed only 60.64% of the measured frame brightnesses on development. The expected fraction under independent exchangeable continuous draws is 77.78%. New noise was independent across 40 small tiles, even though a small change in pose or lighting can affect every tile. This new comparison tests that mechanism. It leaves the first image experiment, all navigation choices and all calibration files intact. Its design uses the first development results and precedes the new fits and the reserved-panel scores.

## Keep the mean fixed

Use the frozen deterministic prediction and the earlier 108-dimensional Gaussian for the four RGB exposures on one 3 × 3 patch. Decompose each centered draw into two components by linear regression, learned without a future observation at inference.

1. The four scalar averages over each patch's pixels and channels carry spatially coherent error. Fit a covariance on their 160-dimensional joint vector across the image and time. Use a regularized Cholesky factor. Keep a control with the original independent draws for each patch.
2. Subtract the least-squares prediction from those averages to recover a detail residual with exactly zero patch mean. Preserve the previous within-patch color and time structure as far as possible.
3. Estimate changing uncertainty with a small neural regression on the frozen mean network's image features, coverage, local contrast and motion information. Predict separate positive scales for the patch averages and detail errors at each location and time. Fit a Gaussian log-scale loss on training residuals only. Choose the saved epoch by the same loss on development. For the combined variant fit the joint covariance after scale normalization. Neither the sampling routine nor the scale network reads targets, the random texture seed or true outcomes.
4. Use the same eight normal draws across all variants and sibling drives. Compare **original Gaussian**, **covariance only**, **scales only**, and **both** on exactly the same starts. Retain the previous mean, selected eight-step flow and wrong-command and pooled-command controls. Change no mean weights. Final clipping may shift a sample average. Limit learned scales and reject changed selection records.

## Evaluation

Use all 6,144 training and 1,024 development starts. Require an exact second fit and a second scoring pass in the same numerical environment. Register the new fit and development report before running on the original test, geometry, lag and grip, and five sensor stress panels. The **combined** variant is the designated comparison regardless of its development score. Never choose a new winner after seeing test results.

Use the original full-clip energy score, retrieval and shifted-command diagnostics. Add the continuous ranked probability score for each frame's mean RGB level, averaged over frames and drives per start. Compute its sample-pair term over distinct draws. Report the fraction enclosed by the eight draws, span, spatial and temporal errors, mean error, costs, failures and changes in the latent image statistics. Bootstrap by start with 4,000 paired draws.

Require the following together on the primary reserved panel for further consideration as a camera generator.

- The combined model lowers both full-clip energy and frame brightness score versus each of the original Gaussian and the selected flow. For each improvement require the lower endpoint of a paired 95% interval to exceed zero. Also require better energy than shifting its commands by three, with the same interval rule.
- Frame brightness enclosure is within five percentage points of 7/9. Retrieval may fall by at most one percentage point relative to the original Gaussian. Keep contact and path evidence separate. A projected brighter image cannot grant clearance.
- Report the variant with changing scales alone. A small or absent incremental benefit when including the shared covariance weakens this hypothesis, even if both improved on the original models.

This is a conditional sampler for a simulated sensor and color pipeline. Its physical relevance is limited by that renderer. No synthetic samples enter the section tests on recorded stereo imagery or the real rover's sensor stream.
