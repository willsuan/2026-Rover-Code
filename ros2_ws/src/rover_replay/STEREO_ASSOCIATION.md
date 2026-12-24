# Associating a stationary stereo burst

[StationaryGate](rover_replay/stereo_burst.py) checks a recorded stream before it can enter the offline terrain experiment. [Tests](test/test_stereo_burst.py) include substitutions and a case the checks cannot detect. A burst is never command authorization.

## Who produces each record?

1. A capture index assigns a session, camera serial, calibration identifier, optical frame, image dimensions, disparity scale, trigger sequence and separate left and right source stamps. Preserve the translated acquisition time and its error using [Stamp](rover_replay/clock.py). A reconnect or clock discontinuity starts a fresh epoch.
2. At the capture boundary, save the SHA-256 of the little-endian unsigned 16-bit disparity bytes. Store it separately from the downstream packet. A zero sample means no measurement. Join six wheel rates in rad/s, yaw rate in rad/s and both requested side velocities in m/s at exposure. Retain feedback acquisition and local receipt times.
3. At the consumer, use an independently established expected stream, epoch and latest trigger. Never infer these from the packet being checked. Pass packets and witnesses in acquisition order. `take` consumes the expected range once, including on a failed attempt. Do not recreate the gate for each attempt. Stop the operation on any failed check.
4. Query `current` again with the newest independent trigger and a fresh clock at consumption. Processing cannot extend the earliest expiry. The returned immutable array is oldest first. In the simulated dataset, slot zero names the newest readout. Median fusion is order invariant.

## Proposed fixture limits

| Quantity | Rule |
| --- | --- |
| Source stamp error | Each at most 2 ms, including translation and rounding |
| Pairing | Union of both optical intervals and feedback interval spans at most 10 ms |
| Order | No overlap between successive intervals, no missing or repeated index, no reversed receipt time |
| Lifetime | Every acquisition strictly younger than 100 ms using the earliest possible acquisition time |
| Stillness | Zero requested velocities, maximum wheel magnitude 0.30 rad/s, absolute yaw rate at most 0.06 rad/s |
| Identity | All readouts distinct and nonblank, observed payload matches the capture index |

A five-exposure sequence at 20 ms spacing consumes 80 ms of the lifetime before processing. That leaves **less than 20 ms** once uncertainty and transport are included. Slow cameras may not support this fixture at all. The offline route experiment uses explicit simulated times. Wall-clock deadlines require a separate end-to-end check on the actual source and computer. Never widen an expiry to accommodate a slow estimator.

## What can still fail?

A digest checks a queue or file association. It provides no independent evidence of physical origin when the capture source itself assigns the wrong scene. A stationary encoder can also coexist with sliding, roll or a shifting mount. Repeated identical readouts might be legitimate on a perfectly quiet sensor. The fixture deliberately declines them. Field qualification needs independent pose or image-motion evidence, measured synchronization and a separate live obstacle check. The controller and independent stop authority must never infer free space from an unobserved or expired cell.
