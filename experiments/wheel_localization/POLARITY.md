# Can the rates contradict their labels?

The [initial right-rear reversal](RESULTS.md) made a six-channel model worse than averaging. The new question is whether **earlier samples** contain usable evidence that the reported direction is inconsistent. An inconsistency can also come from a slipping or unloaded wheel, a mechanical fault, or the wrong mapping. No diagnostic may silently negate a reading, select a healthy wheel, release a command or establish a stopped state.

## Fixed comparisons

1. On a given side, both a positive and a negative measured rim speed must be present. Raise a disagreement at 0.10 m/s in both directions on a single completed block, or at 0.035 m/s on two consecutive blocks. These rounded thresholds were selected after inspecting healthy five-second development and [drift comparison](PROTOCOL.md) drives. Use nominal 140 mm radius. When both sides lack a second encoder there is no peer check.
2. Use a bank of 12 nominal responses for each side. Model zero, one and two blocks of delay and 50, 120, 240 and 360 ms time constants. Track the first-order mean velocity over the actual block. Flag persistent direction conflict only when **every** hypothesis agrees on one direction and an observed wheel runs in the opposite direction by at least 0.08 m/s on two consecutive blocks. The state starts at rest. These effective delays span selected simulation conditions. The bank makes no guarantee about the physical drive.
3. Compare peer, command and either check. The primary measure is a peer warning on a six-channel recording before or at the first model position error over 80 mm, among initially reversed drives that ever cross the threshold. Include alert counts on unaffected drives, detection delays, wrong-side warnings, unobserved faults and monitoring costs. Report the no-peer cases separately. Use the already frozen mixed observer and the entire measured position error, including any error present without the injected fault.

## Evidence

Use the earlier [health corpus](../motion_health/PROTOCOL.md), seed 394627, and reconstruct calibrated **block means** at every 100 ms from 50 Hz observations. Its two-second prefixes have been used for separate health tests. No weights are learned here. Include all 4,096 ordinary drives and 768 approaches in each of five paired conditions. Repeat early and late intervention patterns with one randomly chosen measured channel per drive, matched by scene ID. Apply the sign reversal to the calibrated block value from the first block or after two seconds. Also reverse a complete side from the first block. An unchanging zero rate can carry no direction information. An all-side reversal may agree with every peer.

Count the first warning only. An alert before an injection counts as an early false alarm. Score arrival risk from the model evaluated on the corrupted trace without withholding or rewriting any input. This is a diagnostic comparison with fixed actions. It cannot establish what a changed controller or stopping action would do.

## Initial result and second hypothesis

With six channels, peer conflict started strictly before the 80 mm crossing on all 3,947 of 4,096 ordinary drives that crossed with one sign reversed. The warning occurred on 4,074 of 4,096 affected drives, including 4,074 of 4,075 in which that channel reached 0.035 m/s at least once. There was one peer warning on the clean drives. All five matched conditions warned before all 768 corresponding crossings per condition. With a reversal inserted after 2 s, the peer check preceded 3,623 of 3,687 ordinary crossings and coincided with 64. On combined courses it preceded 726, coincided with 41 and missed the timing of one.

The **entire-side** test broke this approach. The peer check saw one apparent contradiction on 4,096 ordinary drives, identical to its clean result. The response bank flagged 4,031 but anticipated just 823 of 4,038 large errors. It usually waited for the latest plausible response. The bank also triggered on all 768 combined courses and preceded 699 of 768 crossings. The full first-pass report has digest `6b37ffc440179d2fc8997b0efdf1e47b4c2a24f4a560bba7fd97071388818a3a`.

For a second comparison, exploit a condition available only from a known stationary start. Before the first change of direction on a given side, once the request reaches 0.08 m/s, flag a measured **mean** rim speed beyond 0.08 m/s in the opposite direction. If there has been any request in the opposite direction since launch, retire this additional test for that side. Maintain the peer and command checks unchanged. One wheel per side is permitted for the new check. No wheel measurement means no direction evidence.

The new 0.08 m/s threshold comes from examining six thresholds between 0.025 and 0.12 on the original recordings. Confirm with a separate set of 2,048 ordinary drives and five paired 512-drive approach conditions with seed 462539. Keep the old injected channel-selection rule and seeds. Primary comparison is the difference between old and extended warnings **strictly before** the first 80 mm crossing on all ordinary six-channel drives with an entire side reversed. Report clean alarms, missed reversals and weaker layouts. The thresholds describe these fixtures only. A backdriven wheel, towing, a slope, controller braking, incorrect initial rest or a legitimate motor inversion can all violate the assumed sign.

## Confirmation

With every channel on one side reversed, 2,019 of 2,048 ordinary six-channel drives exceeded 80 mm of instantaneous error. Adding the initial-direction check increased warnings **strictly before** that crossing from 375 to 1,927. The paired difference was +76.87 percentage points [74.99, 78.75]. Median warning time among alerted drives moved from 500 to 200 ms. Of the 92 remaining cases, 31 warned on the same 100 ms block and 61 missed that deadline. No warning identified the opposite side alone. In this simulation there was no need to turn an uncertain warning into an automatic sign correction.

| Layout and fault, ordinary | Crossed 80 mm | Earlier, previous checks | Earlier, extended | Earlier or same block, extended | Any warning, extended / 2,048 |
|---|---:|---:|---:|---:|---:|
| Six, one reversal | 1,971 | 1,971 | 1,971 | 1,971 | 2,034 |
| Six, whole side | 2,019 | 375 | 1,927 | 1,958 | 2,025 |
| Six, one reversal at 2 s | 1,846 | 1,813 | 1,813 | 1,846 | 2,022 |
| Four, one reversal | 1,982 | 1,982 | 1,982 | 1,982 | 2,034 |
| Four, whole side | 2,018 | 372 | 1,928 | 1,958 | 2,025 |
| Rear, one reversal | 2,016 | 378 | 1,926 | 1,955 | 2,025 |
| Rear, one reversal at 2 s | 1,953 | 794 | 1,439 | 1,606 | 1,945 |

There were zero direction warnings in the 2,048 clean ordinary drives with any tested layout. There were still 20, 21 and 135 clean drives with large pose errors for six, four and two channels respectively. In each matched six-channel condition the extended test preceded all 512 whole-side crossings. The previous counts were 2 on reference, 459 on lag, 3 on low grip, 2 on tall steps and 464 on combined. A reduced mechanical speed can leave more time before a given position error. The current benchmark excludes transport, computation and intervention delay. These are **sample-time** results.

The second score reproduced with SHA-256 `84f5a58fd32e6089d2c3363d31c3ddb6ff0f43aec34b68565a1bd811c8d48de5`. No field-rate or physical false-alarm limit follows from the observed counts.

### Reproduce

Use the [wheel environment and observer](README.md) and the [health recordings](../motion_health/README.md). Set `r` to the experiment root. Generate these separate confirmation traces, then replay both panels. All commands support `--verify`. The [recording reader](../../tools/rover_lab/rates.md) checks the same direction signals one block at a time.

```sh
parts="reference lag slippery curbs compound"
python -m wheel_localization.tapes "$r/health" "$r/health-tapes" test $parts
python -m wheel_localization.directions "$r/health-tapes" "$r/wheel-net" "$r/wheel-direction.json"
python -m rover_dynamics.episodes "$r/wheel-confirm/test" test 2048 --seed 462539
for p in $parts
do
  python -m rover_dynamics.episodes "$r/wheel-confirm/$p" "$p" 512 --seed 462539
done
python -m wheel_localization.tapes "$r/wheel-confirm" "$r/wheel-confirm-tapes" test $parts
python -m wheel_localization.confirmation "$r/wheel-confirm-tapes" "$r/wheel-net" "$r/wheel-confirmation.json"
```
