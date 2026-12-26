# Can earlier stereo measurements temper overconfidence?

This follow-up began after seeing the development clip and the first results of the [appearance study](../PROTOCOL.md). On its first held site, about one in five geometric predictions accepted by the spatial model at score 0.95 was wrong under combined light, dust and sensor faults. Keep those results unchanged. This is a separate experiment with fresh sites.

Freeze the original spatially augmented geometry model. Reuse its **uncorrected** right-view disparity, input support, tracking decisions and definition of a correct hit. Additional training now includes examples of the severe compound fault. This tests transfer across terrain within a known disturbance family. It gives no evidence of calibration on a vehicle.

## Fixed split

| Role | New site seeds |
| --- | --- |
| Fit recalibration | 401, 409, 419, 421, 431 |
| Select epoch | 433, 439 |
| Evaluate | 443, 449, 457, 461, 463, 467 |

Use one 16-frame clip per site. Cycle through starting indices 0, 17, 34, 51, 68 in the listed order across all splits. Render the clean, lighting, haze, sensor and compound streams at the appearance study's **test severity**. Keep the one-frame left blackout at offset eight under sensor and compound faults. In the test split only, add a diagnostic compound stream with a periodically changing left-camera gain never used in training. Preserve the blackout exactly.

## Compare confidence without changing the map

* **Frozen** uses the existing geometry score.
* **Platt** fits a slope and bias on the clipped log odds of that score.
* **Local** learns a residual on the log odds using the frozen score and original per-ray features.
* **Temporal** keeps that architecture and adds measured depth agreement from up to three earlier pairs, plus frame-level indicators derived from the current and previous left images, the motion fit and projected support. The local control receives zeros for these added columns.

Each fit gets the same supported pixel identities, up to 2,048 uniformly drawn without replacement per successful interval. Use two 24-unit hidden layers per residual model, the same initialization and 18 training epochs. Select each epoch independently by pooled validation Brier score. Lock all methods together before the first new test site. A tracking loss refuses the whole frame and clears the chain. Neither the current right image nor any oracle value is available during projection or scoring inference. Current stereo becomes available to subsequent steps only.

## Fixed outcomes

Average within sites, then weight the six sites equally. Retain every requested interval for coverage and refusal rates. Pool accepted-ray counts within a site and condition when measuring threshold error. Compute Brier on supported rays, and error among the top 25% of supported rays within each successful frame, then average frame scores. Report the failure rate and full-canvas coverage at confidence 0.95. An empty selection has unknown conditional error.

The primary test is the **compound** condition. Prefer the temporal model for this simulation study only when all of these pass.

1. Mean Brier score and equal-retention error improve on every control, with lower Brier than local on at least five sites.
2. Every site accepts some rays. Error among accepted rays is at most 5% at least five times in six.
3. Mean accepted area retains at least half of the frozen model's compound coverage and 95% of its clean coverage.

Report failures and the extra cost even if the mean scores improve. Treat the new exposure perturbation as a separate stress test. These thresholds are comparison rules for a camera experiment. They cannot authorize a vehicle action.
