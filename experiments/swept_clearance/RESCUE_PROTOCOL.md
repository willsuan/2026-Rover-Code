# Search again on unseen declined requests

The original four combined blocks included 293 declines by the swept policy in the preliminary drive records. The earlier route completed 40 of those. These observations motivated this follow-up. None of A through D is held out for this question. The original [route](PROTOCOL.md) and [gate](GATE_PROTOCOL.md) comparisons stay frozen.

## Two fixed blocks

Draw the complete combined camera condition at seed 983341 (E) and 983359 (F), indices 0 through 255 in both. Inspect all 512 parked surveys. Trigger only when the original frozen swept planner declines. Run the physical comparisons on every such trigger, including requests with no observed support and those for which none of the methods departs. Re-execute the panel independently, compare recorded inputs, commands, solved poses, contacts and verdicts. No early stopping or extension. Repeats do not increase the number of roads.

## Policies

* **Swept** is the unchanged original rule. The trigger set consists entirely of its declines.
* **Earlier if available** takes the selected camera-return plan when it departs. This isolates the opportunity and risk of using the old plan without the additional sweep.
* **Fallback** is the fixed [gate control](GATE_PROTOCOL.md). On a clearance refusal it takes the old plan only with observed support of at least 48 percent, sampled shaft gap of at least 20 mm and greater than the interpolation allowance, and tire margin of at least −100 mm. It retains the original decline otherwise.
* **Search** retains every fallback choice to depart. On the remaining clearance refusals, permit one new search that distinguishes tires from non-tire links. Do not reconsider a refusal for weak or missing evidence, insufficient measured support, fragmented geometry or excessive demand.
* **Strict** sees exactly the same ranked path as Search and vetoes a new path if its raw tire margin falls below the original 12 mm reserve or fails to exceed its interpolation allowance. Existing fallback choices stay unchanged. This separates a change in tire requirements from the benefit of additional search.

For all methods retain the original requested pose, original route duration, same paired stereo measurements, motion observer, image outage and actuator model, and the same 2 ms contact and fixed-endpoint arrival rules. Use no post-start or privileged information to select a proposal. Never splice commands.

## New search and independent vetoes

Use the frozen calibrated block estimates, learned tracking residual and nominal mechanism. Allow up to 100 mm of credit on a tire’s planar separating-axis margin when that block’s estimated top does not exceed the nominal wheel radius. Apply no credit to any shaft or higher block. Penalize actual tire overlap in the steering cost even where credit is available. Use the existing clamped route lattice, three refinements and a shortlist of at most 24. The new trajectories still have to pass all of the following checks.

1. Retain the original wheel-distance budget, including the 0.915 m/s planning speed, and the requested start and endpoint geometry.
2. Require at least 48 percent measured route support, independent of inferred geometry. A predicted obstacle never creates observed support.
3. Across the nominal path, learned tracking prediction and timed command, require every sampled shaft and adjusted tire gap to exceed or equal 20 mm **plus** the largest nearest-sample travel allowance. Thus a credited tire at the limiting margin has less than 80 mm of raw overlap on the samples. Keep the raw shaft and tire numbers distinct. The adjusted tire number is a search allowance and does not demonstrate a successful climb.

Record the original reason for every trigger. Distinguish vetoes at the shared terminal pose, no eligible route in the bounded search, loss of support and failure at the final scheduled reference. A failed finite search cannot show that no path exists.

## Evaluation

The primary comparison is Search minus Fallback on E+F. Report gained and lost contact-free arrivals and added and removed strikes with paired 4,000-resample intervals, seed 2731. Show rates per triggered decline and differences per screened request. Unchanged untriggered actions contribute exactly zero to policy differences by construction. They are not simulated here, so do not report an absolute success rate over all screened roads. Show both blocks separately. Compare Strict with Search and include the unchanged refusal and permissive earlier choice as controls.

Consider Search for more simulated testing only if it gains arrivals with a strictly positive lower paired bound at both denominators and adds no strikes against Fallback. Require the same comparison against Strict to attribute gains to the changed tire requirement itself. Report new incidents even if an aggregate rate improves. The subset was deliberately selected by a preflight refusal. No contact rate here estimates risk over all operations.

Use one numerical thread. Time the full preflight from the parked stereo pair, including both proposals, fallback and any further search. Report medians over three warmed passes per request, then median, 95th and 99th percentiles and maximum across requests. Show the subset that ran the additional search separately. These are offline timings on the test host.
