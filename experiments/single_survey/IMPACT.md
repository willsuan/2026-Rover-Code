# Separating terrain, path and tracking evidence at first contact

This is a retrospective diagnostic of the [one-depth drives](RESULTS.md) and the [stereo-pair comparison](../stereo_height/PROTOCOL.md). It can use the otherwise hidden terrain **after** scoring. It cannot change the route, command or arrival label.

For every drive with a non-tire strike, restore the exact physical scene and controller demands. Verify the whole 20 ms pose history, every 2 ms force sample, affected component and time. At the first solver sample over 1 N, identify the highest-force non-tire pair at that instant. Record the world position, obstacle, actual chassis pose and articulated link geometry. The component at maximum force later can differ.

For an outer suspension capsule versus a raised box, consider the 25 mm-radius disc centered at the **nominal** wheel-side end of that arm. This is the low point in the planner stencil. Measure signed planar gap to the exact rectangle of the impacted box. A negative value means overlap in projection, regardless of height. Evaluate the following paths.

* Use the entire intended reference expressed in the measured startup frame and transformed back through the physical start, sampling the recorded trajectory at 2 ms intervals by linear interpolation. This retains the registered offset seen by the planner.
* Use the true body poses through the first strike sampled from the solver, with the same nominal endpoint and disc. Retain yaw. The two-dimensional proxy omits articulation, roll and pitch.
* At contact, compare the same projection with that of the actual articulated capsule. Record which camera cells lie over that box, how much of it was flagged and how much was measured. A narrow box may contain no cell centers.

Classify the event by the first nominal sweep that overlaps. Record events outside this test separately. Report the minimum signed gaps and the distance of the physical link point to the nearest intended point. A difference localizes an inconsistency. It cannot by itself identify the responsible sensor, prove a causal intervention or certify that a planned path is traversable.

## What the first replay found

Of the 56 strike events across the three conditions and the three methods, the planned proxy already overlapped the exact obstacle on 36. Another 13 first overlapped on the executed path. Seven retained a positive proxy gap even on the driven path. The camera contour marked no cell center over the impacted box in 21 cases. These events share roads, so event counts are descriptive.

| Learned contour, combined road | Strike time (s) | Reported planner gap (mm) | Nominal tip on registered path (mm) | Nominal tip on driven path (mm) | True tip at contact (mm) | Marked / all cells on box |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5.140 | 55 | 49 | −5 | −9 | 61 / 80 |
| 85 | 5.574 | 54 | 133 | −3 | −4 | 24 / 32 |
| 154 | 3.418 | 51 | 1 | −1 | −2 | 45 / 50 |
| 168 | 4.016 | 104 | 57 | 8 | 3 | 49 / 49 |

The reported gap uses all nominal planning points against a raster. The three diagnostic columns isolate the **striking arm and its box** in continuous plan view. On road 85 the actual lower end at contact was 456 mm from its closest registered intended end position. On road 154 the separation was only 3 mm. The planner's small apparent spare margin on that road had already disappeared in the continuous rectangle check. On road 168 even the measured end disc missed the collision although every cell center over that box was labeled. A better overlap score alone cannot repair that test.

Reproduce with `python -m single_survey.impact "$r/survey-models" "$r/survey-drives" "$r/survey-drive.json" "$r/survey-impact.json"`. Use `--verify` to repeat the mechanical replay. Both passes produced SHA-256 `fe67bf65f40f8fd4b80b1ef62fe5fedd2b6624378d105b0608346f15c0c869aa`.
