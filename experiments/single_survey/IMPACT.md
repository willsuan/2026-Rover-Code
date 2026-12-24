# Separating terrain, path and tracking evidence at first contact

This is a retrospective diagnostic of the [one-depth drives](RESULTS.md) and the [stereo-pair comparison](../stereo_height/PROTOCOL.md). It can use the otherwise hidden terrain **after** scoring. It cannot change the route, command or arrival label.

For every drive with a non-tire strike, restore the exact physical scene and controller demands. Verify the whole 20 ms pose history, every 2 ms force sample, affected component and time. At the first solver sample over 1 N, identify the highest-force non-tire pair at that instant. Record the world position, obstacle, actual chassis pose and articulated link geometry. The component at maximum force later can differ.

For an outer suspension capsule versus a raised box, consider the 25 mm-radius disc centered at the **nominal** wheel-side end of that arm. This is the low point in the planner stencil. Measure signed planar gap to the exact rectangle of the impacted box. A negative value means overlap in projection, regardless of height. Evaluate the following paths.

* Use the entire intended reference expressed in the measured startup frame and transformed back through the physical start, sampling the recorded trajectory at 2 ms intervals by linear interpolation. This retains the registered offset seen by the planner.
* Use the true body poses through the first strike sampled from the solver, with the same nominal endpoint and disc. Retain yaw. The two-dimensional proxy omits articulation, roll and pitch.
* At contact, compare the same projection with that of the actual articulated capsule. Record which camera cells lie over that box, how much of it was flagged and how much was measured. A narrow box may contain no cell centers.

Classify the event by the first nominal sweep that overlaps. Record events outside this test separately. Report the minimum signed gaps and the distance of the physical link point to the nearest intended point. A difference localizes an inconsistency. It cannot by itself identify the responsible sensor, prove a causal intervention or certify that a planned path is traversable.
