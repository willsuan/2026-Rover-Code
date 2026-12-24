# Stop placement and settling

Earlier [terminal observations](../post_approach/RESULTS.md) and [geometric reanalysis](../clearance_study/RESULTS.md) suggest two changes that do not add sensors. Move the requested stop towards the middle of the region that can be confirmed, and delay the single terminal observation while keeping the same zero request. The latter addresses a known case in which wheel measurements suggested rest while the chassis was still sliding. Also test a larger terrain reserve separately.

This is an independent simulated comparison with seed **1025923**. Use 744629 only for the software check. Keep the six-wheel model, stereo errors, controller, post distribution, survey checks, prior consistency, tilt/contact interlock and success conditions of the earlier post study. Run 256 ordinary, 384 combined, 256 offset stress and 320 [changed mechanics](../progress_study/PROTOCOL.md) courses. The changed condition inherits the combined map and imaging parameters. All conditions retain a vertical post axis without a post collider. Never pool matched indices across conditions as independent.

| Policy | Anchor | Axial aim | Minimum predicted terrain gap | Reconsider an axial route |
| --- | --- | ---: | ---: | --- |
| map | Nominal map | 1.220 m | 0.050 m | Only when refused |
| centered | Nominal map | 1.175 m | 0.050 m | Only when refused |
| sight | Measured before departure | 1.220 m | 0.050 m | Only when refused |
| close | Measured before departure | 1.175 m | 0.050 m | Only when refused |
| buffered | Measured before departure | 1.175 m | 0.080 m | Also below 0.11 m nominal clearance |

The shorter aim is the smallest center that fits the existing 1.15 m lower search radius and both 25 mm coarse perturbations. All policies use the same region search, terrain coverage, planning pressure, route schedule and measured pose assumptions. A sighting failure still declines a sighted drive. Keep the map agreement check at 0.36 m in all cases including stress. The sensor-free change to the terminal calculation is the [projected support check](../clearance_study/README.md), with all three original uncertainty allowances and a further 50 micrometres for numerical comparison. No policy gets joint angles.

## Measurement

The policy drives for 7.2 seconds. Record the original 1.0 second zero interval and a prespecified 1.4 second alternative. Continue the original motor delays and the same simulator history for another 400 ms in every case, including holds. Check the entire original pose and force prefix. Capture a fresh, unique stop window for each alternative, matching noise draws for the paired comparison. Evaluate a **single** terminal decision at each fixed duration. Never retry the shorter check, move again or select whichever was successful. Preserve the high-rate impact and minimum sampled post distance checks over each whole trip. Record all physically invalid camera indications, including those which would be withheld by a separate ideal event monitor.

Primary comparisons on combined courses are **centered versus map** with the longer wait for both (complete confirmations on all requests) and **1.4 versus 1.0 seconds** on the centered policy (unsettled physical endpoints). Also report change in strikes for buffered versus close, cost in declined requests, distance failures and wrong indications for all conditions and arms. Report physical qualification separately. Use matched bootstrap differences on 4,000 resamples of whole indices per condition, seed 2731. Small numbers of discordant pairs limit inference. Any indication failing a mechanical, timing, identity or distance check is still an error. Simulation time excludes processing latency and transport.
