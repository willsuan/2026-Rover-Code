# Can a second route recover a declined start?

This is a separate secondary experiment. The [original 1,024-road study](PROTOCOL.md) keeps its hypotheses, full denominator and decision rule. Its route policies remain frozen at `d614069`. Planning for this follow-up began after viewing part of block B, including successes and new strikes. B is development for this purpose. Exclude A too. Use C and D as a paired test with 512 requests. Use the entire changed, test, bands and soft blocks as four separate stress tests with 384 more requests. All six of these blocks are still undrawn when specifying this comparison. They overlap the original study, so the new test contributes no additional independent roads to it.

## Method

The earlier selected route and the new swept route have the same controller and correction. Both are chosen from one measured pose, the requested path and one parked stereo pair. Compute both proposals and a second independent sweep of the earlier path against the same inferred blocks. The gate can choose only one of these two options, including its existing decision to decline. No commanded path is spliced or altered.

The earlier proposal is eligible as an alternative when it departs and meets the original 48 percent observed support minimum. Require the complete nominal and predicted suspension paths and timed commands to retain at least 20 mm of sampled gap, greater than the interpolation allowance. Require a minimum tire separating-axis margin of at least −100 mm. An overlap in a conservative tire rectangle is possible here. Tires can roll onto a low block in the simulator. Tire overlap still carries physical risk, especially with unknown suspension motion. Do not override missing evidence or an invalid view. Only clearance refusals can be reconsidered.

Fit two logistic models to earlier selected departures using only the 512 historical development requests from seeds 771941 and 771961. Estimate a score for a contact-free arrival and a separate score for a non-tire strike. Use six inputs, all available before motion. They are the minimum shaft and tire margins, inferred block count, wheel distance demand, total heading variation over the last 20 spatial intervals and predicted absolute terminal yaw residual. Clip the first two to [−20, 100] mm and [−100, 100] mm, respectively. Standardize on training rows, then clip each standardized input to ±4. Use 18 Newton updates with ridge penalty 6 on slopes and 0.05 on the intercept. The output scores come from a small biased sample and have no probability calibration guarantee.

## Matched rules

Each gate receives the same two proposals. Compute the same features and scores for all rules. No extra search or simulator rollouts are available to one gate alone.

* **Fallback** keeps the candidate when it departs. For an eligible clearance refusal, it takes the earlier eligible route.
* **Effort** uses the same fallback. If both routes are available and the earlier one is eligible, choose it only when it has strictly lower wheel distance demand.
* **Learned** uses the same fallback. When both routes are available and the earlier one is eligible, compare the arrival score minus three times the strike score. Choose the earlier option only if it leads by more than 0.10.
* **Any departure**, a permissive control, uses the earlier route whenever the candidate declines. Include the unmodified selected and candidate rules as references.

Choose solely from the survey before consulting either archived outcome. Verify that both reference choices match the sealed paired records. Because each action has already been executed from the same initial state with the same response law and noise, the outcome of the chosen action can be read exactly from its matched trajectory. Recheck the physical arrival labels. Neither fitting nor selection can use post-start outcomes of a test road. Repeat the fit and evaluation independently.

## Decision

The primary follow-up contrast is learned minus candidate on C and D pooled, using the original arrival and strike definitions and paired 4,000-draw bootstrap with seed 2731. Keep all declines in the denominator. Require a strictly positive lower 95 percent bound for arrival improvement and no extra strikes in total against the candidate to consider the learned gate for further simulation. Also require no fewer arrivals and no more strikes than the selected reference. A claim for the learned choice itself additionally requires a strictly positive lower bound against fallback and no more observed strikes than fallback. If this added test fails, do not credit the benefit to learning.

Report the same paired contrasts versus all other rules, each individual block, starts, recovered or lost arrivals, and any new strikes. Compare simple fallback versus candidate using the same descriptive counts and intervals. The controls and stress results are descriptive. These choices were informed by exploratory development trials. Small differences or zero new strikes do not bound field risk.
