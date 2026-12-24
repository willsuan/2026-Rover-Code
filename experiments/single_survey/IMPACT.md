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

## Checking the complete link in three dimensions

A second replay measures distance from the actual capsule centerline to the solid box, subtracting the radius. The distance along the axis minimizes the convex squared distance to the box. An intersection of the axis itself saturates the gap at minus the radius. A positive end gap can coexist with a negative full-link gap.

At the first strike this independent calculation matched all 56 solver distances to within 1 nm. Three would have been missed by checking only the real lower cap. On combined road 168 the end sphere still had **5.10 mm** of room. The closest point was **18.12 mm up the axis** and its surface intersected the box by **0.12 mm**.

Freeze the link as it sat after the stationary history. Transport its centerline with each body's planar position and heading, preserving its original absolute heights, tilt and articulation. The resulting link touches the true box on 34 of the 56 registered paths. It touches only on the executed path in 19 more, including five of the seven outside the original disc sweep. The remaining three need the changing geometry to reproduce the strike in this check. Freezing the link at the striking configuration instead brings the registered count to 36. These frozen-shape sweeps do not simulate a suspension following an alternative path.

| Learned contour, combined road | Parked shape on plan (mm) | Parked shape on driven path (mm) | End sphere at strike (mm) | Whole link at strike (mm) |
|---|---:|---:|---:|---:|
| 0 | 52.96 | −0.34 | −0.06 | −0.06 |
| 85 | 133.40 | −2.27 | −0.67 | −0.67 |
| 154 | 1.59 | −0.08 | −0.15 | −0.15 |
| 168 | 59.68 | −2.45 | 5.10 | −0.12 |

All four learned failures here have a positive planned gap to this specific box even with a complete parked link. Better contour alignment may help road 154. A planner that follows a different curve in practice needs a tracking check as well.

```sh
python -m single_survey.link_gap "$r/survey-models" "$r/survey-drives" \
  "$r/survey-drive.json" "$r/survey-impact.json" "$r/survey-link.json"
```

Both passes produced SHA-256 `5c388e3bfe2b9c19454022acbeee6f803f91132e7aeca2a67d9349b32fcb1b8d`. Repeat with `--verify`. For the stereo study use `height-` in the five paths and pass `--previous "$r/survey-models"` to both diagnostics.
