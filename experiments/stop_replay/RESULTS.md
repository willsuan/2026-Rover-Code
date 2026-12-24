# Why the delayed stop deserves a regression

This is **one selected rolling-tracker approach** that ended 1.163 m short. We use the recorded commands and the same MuJoCo 3.3.7 fixture throughout. See the [replication steps and sensitivity design](README.md). Performance estimates belong to the [larger panel](../progress_study/RESULTS.md).

| Command history | Alarm | Change | Travel after change | Final error | First non-tire contact |
|---|---:|---:|---:|---:|---|
| Original | — | — | — | 1.163 m | None |
| Linear | 3.8 s | 3.8 s | 0.063 m | 1.761 m | None |
| Linear + delay | 3.8 s | 4.0 s | 0.107 m | 1.710 m | None |
| Required speed | 4.8 s | 4.8 s | 0.071 m | 1.496 m | None |
| Required speed + delay | 4.8 s | 5.0 s | 0.215 m | 1.473 m | 6.570 s |

The outer step under the right side is 124.75 mm high. After the 5.0 s change, the filtered velocity targets keep acting. The vehicle moves forward, reverses and slides sideways. Its most negative forward and lateral body velocities are −0.164 and −0.183 m/s. A right-front suspension link reaches the step at (1.603, −0.637, 0.124) m. The peak of 679.6 N occurs at the first qualifying solve. The endpoint monitor observes it at 6.580 s. This is the strongest simulated normal force on one contact point. No damage criterion has been established.

## Is this an artifact of the integration step?

The original drive has no strike at any of the three baseline resolutions. With the 5 s change they all strike the same arm. The predicted times differ by 344 ms and the range of change times producing contact is narrow. Even adjacent decisions can differ. Do not turn these times into a brake delay setting.

| Solver interval | Changes resulting in impact, inclusive, 20 ms grid | First at 5 s change | Peak |
|---|---|---:|---:|
| 1 ms | 4.92–5.04 s | 6.424 s | 676.3 N |
| 2 ms | 4.94–5.02 s | 6.570 s | 679.6 N |
| 4 ms | 4.96–5.02 s | 6.768 s | 698.3 N |

## Model sensitivity

Each entry counts strikes in 101 branches from one command tape. For paired perturbations the first number is the lower setting and the second the higher setting. The lower lateral position moves the right-hand step away from the centerline. Signs refer to the change in the parameter, including signed world y. The 3.8 s change is the earliest considered. Reusing a command tape isolates plant effects and cannot evaluate closed-loop performance under a different plant.

| Change | 1 ms | 2 ms | 4 ms | Strikes in unmodified drive |
|---|---:|---:|---:|---|
| Baseline | 7 | 5 | 4 | None |
| Lateral position ±15 mm | 0 / 15 | 0 / 12 | 0 / 18 | None |
| Step height ±5 mm | 0 / 85 | 0 / 85 | 0 / 85 | Both |
| Surface friction ±0.10 | 8 / 7 | 6 / 7 | 0 / 3 | None |
| Payload ±2 kg | 4 / 10 | 3 / 10 | 0 / 7 | None |
| Torque cap ±2 N·m | 7 / 7 | 5 / 5 | 4 / 4 | None |
| Delays ±20 ms | 7 / 7 | 2 / 2 | 7 / 4 | None |
| Response times ±10% | 7 / 2 | 7 / 1 | 0 / 4 | None |
| Alternative compliance | 82 | 82 | 82 | All |
| Stiff contact | 0 | 0 | 0 | None |
| Spherical tires | 0 | 0 | 0 | None |

With the higher step and the alternative compliance the rover can strike **before** the changed command. With stiff contact, 16, 13 and 14 branch endpoints respectively still fail the 10-sample rest check. Removal of a strike does not imply successful recovery.

All 54 full-length references and 5,454 branches were regenerated and verified, with a fresh check of the shared prefix at each branch. Exact trajectory hashes include joint positions and the largest non-tire normal force from each solve. A second run recreated each file.

| Integration step | Report SHA-256 |
|---|---|
| 1 ms | `603963bba696e7268e77d92cc39afbc383ca0e3e41adbd99134f968e5dcf4c1d` |
| 2 ms | `cc9b07334ca95eb89d57409e7dff46ac9258d22348500386bd54458a00eded31` |
| 4 ms | `76611f8792b18dd0a4077e327559bacf4c89c9df2999c9c2019722c7f4842aba` |
