# Can fresh 5 Hz stereo improve the fitted response?

Separate simulation protocol, registered while [the original experiment](PROTOCOL.md) is generating and before reading its measured outcomes. The original six policies and their results do not change. The first pilot confirmed that the three matched position alternatives share a command-and-gyro body velocity even when a 200 ms camera measurement is available. That velocity is a potential source of error under slip. This experiment tests whether the frozen optical measurements can correct it without adding frames, wheel sensors, a new fit or later absolute fixes.

## Frozen correction

In the existing identified controller a decision follows every two completed 100 ms intervals. The two corresponding body velocities come from the no-encoder prior. Keep the launch, pose, gyro heading, gains, forecast bank, candidate search, commands and decision clock as in the [first design](PROTOCOL.md). Both new methods use the pinned Precision position reader unchanged. The only intervention is to update the latest **completed** velocity pair before a decision.

On a received even stereo slot at index i, require a valid near edge with its anchor exactly i − 2. Accept its coarse displacement residual only with the existing strong flag. Accept a refined residual only if refinement succeeded and passes [the frozen reliability test](../precision_motion/fusion.py). Residuals measure displacement relative to the prior in the launch frame. Do not difference corrected poses. Do not use long edges, learned pose offsets, predictions or uncertainty radii as velocity measurements.

1. **Weighted**, the registered candidate, adds the coarse and refined residuals multiplied by their own frozen near-edge masses from the selected pose filter. Zero a rejected contribution. Leave all other mass on the prior, with no renormalization. This tests whether the existing position weights also usefully shrink velocity errors.
2. **Direct**, the simple optical control, takes the full reliable refined residual if available, otherwise the full strong coarse one.
3. **Precision**, the matched control, keeps the same 5 Hz position and uncorrected command-and-gyro velocities.
4. **Targeted native** and **Incumbent** retain their own 10 Hz optical velocities, as defined in the first protocol.

For the two corrections clip the residual vector length at 60 mm, equivalent to a maximum speed change of 0.30 m/s over 200 ms. This fixed bound limits the influence of a single edge. Rotate that speed change into each interval's own body axes at its gyro midpoint and add it to the prior. This is the least squared change in the two velocities that reconstructs the bounded displacement after rotating back into launch axes. Preserve the measured yaw rates. The identified controller uses forward and angular speeds. Record lateral velocity too for the consistency check.

Each pair is completed and sealed before a plan consumes either velocity. Never revise a pair that was already used. Record missing images, absent anchors, stale edges, invalid edges, insufficient support, accepted and capped corrections separately. Unsupported intervals keep their original velocities. A previously accepted interval can remain in the original two-second response fit at its own timestamp. It cannot fill a gap. No fitting or correction after a latch or the last plan. Keep coast imagery and pose diagnostics through 8.2 s for departures. A declined survey never launches. Blind is a simulator diagnostic only.

## Independent draws

Use the same scene and image generator, first consecutive indices from zero. The two combined blocks are independent draws from that same generator. All adverse panels pair with the first combined block. Ordinary is an independent nominal draw. Reserve seeds 873229 and 873233 for pilot checks only.

| Block | Seed | Count |
| --- | ---: | ---: |
| combined | 873251 | 192 |
| repeat | 873271 | 192 |
| ordinary | 873263 | 96 |
| restored, bands, soft | 873251 | 32 each |
| glare | 873251 | 64 |
| blind, changed | 873251 | 32 each |
| raised, lowered, pitch | 873251 | 16 each |

This gives 752 requests with 480 independent base indices. Run all five policies on every request, including all refusals. Regenerate and compare in a separate process. Rebuild the controller's plans and forecasts from completed prefixes, independent of the physical outcome scorer. No numerical changes after measurement starts. No early stopping or extra draws.

## Decision and diagnostics

Primary outcome is Weighted minus Precision contact-free settled arrival rate on the 384 combined requests in table order. Use the earlier [terminal criteria](PROTOCOL.md), 4,000 whole-request paired bootstrap resamples and seed 2731. Report the two combined blocks, all other panels and every control separately, including gains, losses, added and removed strikes. Keep individual new impacts visible even when aggregate counts improve.

For mechanism only, on each Weighted history compare its corrected and original absolute forward-speed errors on the same intervals feeding decisions. Use true simulated planar displacement over each interval rotated into its physical midpoint heading and divided by 100 ms. Include all completed pairs used by a subsequent plan, including fallbacks. Average errors within each drive first. Exclude and count requests with no such interval. This diagnostic uses physical truth after simulation and never enters a decision.

Advancing to another simulation requires the lower primary arrival bound above zero, plus an upper paired bound below zero on the within-drive corrected minus original speed error. Require no fewer combined arrivals and no more combined strikes than any control. Also require no fewer arrivals and no more strikes than Precision on each other panel and than both native controls on ordinary. No promotion on regression. Direct remains a control regardless of outcome. These comparisons cannot authorize a real drive or establish a timing guarantee.

For illustration keep the earliest combined gain, loss, added strike and removed strike versus Precision, if present. In each direction prefer the first block before repeat. A gain or loss cannot substitute for the full numerical comparison.
