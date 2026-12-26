# What happens if the simulated rover requests a stop?

A signal before the first force does not establish that the rover can stop in time. This follow-up changes **only a copy** of the simulated side-speed requests after a causal warning. The original route, gate and passive warning experiments keep all their recorded outcomes.

## Inputs and comparisons

Use the frozen [warning study](WARNING_PROTOCOL.md) and its original split. B is development, D is the independent comparison, A and C are supplemental, and the other four blocks are separate stresses. At registration A and C were being generated, D and the stress cases had yet to begin and no intervention outcomes had been inspected. Report each block and a descriptive A+C+D total. Treat the two planners separately on the same requests. A repeated simulation verifies the run without adding observations.

The unchanged drive is the control. Test the first **twist** warning with 0, 100, 200 and 400 ms of extra reaction time. A 100 ms offset is one observation period. A 200 ms offset is one decision period. For an additional control require two consecutive warnings and react at the second with no extra delay. Compare that confirmation rule directly with delaying the single warning by 200 ms. Never condition the decision on whether a strike would have occurred or how early the alert was. Use every signal, including those after an initial strike.

## Simulation

For each intervention, replay the original unrounded demands through the interval just before the cut. Replace the demand at the cut and every subsequent demand with zero through 8.2 s. The original tracker has the same observations before the cut, so the original prefix includes its normal steering, any holds and its response to the returning camera. The permanent zero request needs no future commands. It has the original velocity servo, actuator queues, filtering, torque limits, ground interaction and free motion. No solver state may be reset at the cut.

Require identical prefix poses and fine contact-force samples, including the shared endpoint solve. Force above 1 N on any non-tire pair at any time in the drive counts as a strike. Report the first such solve and post-cut travel. Score declines and all permanent interventions as failed completions. Keep the earlier success criterion unchanged for unaltered runs. Verify all reported outcomes by a second execution.

## Reporting

Preserve the number of requests, departures, declines, successful arrivals and strikes for the original controls. Report cut count, cuts on unstruck drives, successful arrivals lost, strikes removed, new strikes caused by the stop, remaining strikes and unsettled endpoints under each intervention. Separate an existing strike in the shared prefix from one first observed after the altered request. Include all blocks even if none of the alerts helps. A permanent cut never demonstrates recovery or resumption of the mission.

For a delay illustration inspect B/97 and B/129 first, then the remaining B incidents in numerical order and, only if needed, other blocks with explicit selection labels. Prefer a case where an immediate cut avoids a strike but a delayed cut does not. If no such case exists, show the unchanged verdict. Present every delay for the selected case. The comparison is disconnected and synthetic. It estimates neither real braking distance nor an allowable hardware delay.
