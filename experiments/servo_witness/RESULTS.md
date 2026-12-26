# A held request exposed a false camera correction

An independent servo log caught all three false confirmations in 144 matched starts when the markers and measured turret yaw moved together. It did this by **withholding every affected reading**. Sharing the error with the request log defeated this check. When both simulated cameras really moved, the same diagnostic preserved all 62 correct confirmations and introduced zero false holds. [Protocol](PROTOCOL.md) · [Replay](README.md)

These are deliberately paired synthetic sensor interventions. They do not show the rate of such faults in the field. No command, corrected camera transform or hold was sent to a rover.

## One missed placement, four readings

Run the [one-scene replay](README.md) on matched start 143. The tool finished **6.374 mm** from the goal with a 5 mm acceptance radius. Each row observes the same physical transfer. The selection favors a clear false confirmation that passes the shared-error control.

| Observation | Optical estimate | Terminal discrepancy | Independent | History |
| --- | ---: | ---: | --- | --- |
| Nominal | 6.422 mm | 0.082 mm | Outside | Outside |
| Lenses actually moved | 6.480 mm | 0.082 mm | Outside | Outside |
| Marks and encoder shifted | 2.053 mm | 7.738 mm | False confirmation | Withheld |
| Shift also in request log | 2.053 mm | 0.082 mm | False confirmation | False confirmation |

Rotating the actual lenses and oppositely rotating every mark produced the same ideal projected corners. The largest absolute coordinate difference over both test groups was below 2.3 × 10⁻¹³ pixels. The foreground occlusions and depth observations can differ. The registration error over the surveyed disk in this example was 0.065 mm after actual lens motion and 11.339 mm after mark motion.

## Every requested transfer

| Group | Starts | Held before motion | Motions | Settled | Within 5 mm | Post-release impulses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 144 | 51 | 93 | 93 | 64 | 76 |
| Shifted appearance | 96 | 21 | 75 | 75 | 53 | 62 |
| Non-target | 72 | 72 | 0 | 0 | 0 | 0 |

The frozen planner proposed no wrong tools. There were no mechanical refusals after proposal, losses, unintended contacts, added contacts or other transfer failures in these starts. One shifted observation failed the independent plate check under nominal sensing. No intervention changes these physical counts.

An accepted registration can support a confirmation, an outside result or an uncertain interval. A **false hold** counts an added withdrawal of an accepted registration with at most 1 mm maximum registration error over the survey disk. A true confirmation can still rely on badly registered coordinates. We count its loss separately.

## The main comparison

Counts in each cell give matched and shifted appearance results, respectively. History uses the final 3.5 mm veto and three of five distinct synchronized discrepancies within 1.5 mm. All numbers retain the 144 and 96 separate starting requests.

| Intervention | True confirmations, Independent → History | False confirmations, Independent → History | Accepted frames over 1 mm error, Independent → History | Added false holds | True confirmations lost |
| --- | --- | --- | --- | --- | --- |
| Nominal | 62/47 → 62/47 | 0/0 → 0/0 | 0/0 → 0/0 | 0/0 | 0/0 |
| Actual lens motion | 62/47 → 62/47 | 0/0 → 0/0 | 0/0 → 0/0 | 0/0 | 0/0 |
| Coupled yaw fault | 0/3 → 0/0 | 3/3 → 0/0 | 93/74 → 0/0 | 0/0 | 0/3 |
| Only final yaw biased with displaced marks | 0/3 → 0/0 | 3/3 → 0/0 | 93/74 → 0/0 | 0/0 | 0/3 |
| Common offset also in request | 0/3 → 0/3 | 3/3 → 3/3 | 93/74 → 93/74 | 0/0 | 0/0 |
| Small coupled fault | 59/44 → 0/0 | 2/1 → 0/0 | 93/74 → 0/0 | 0/0 | 59/44 |
| Increased encoder noise | 60/46 → 60/46 | 0/0 → 0/0 | 0/0 → 0/0 | 1/0 | 0/0 |
| Noise and small fault | 58/44 → 0/1 | 2/1 → 0/0 | 88/73 → 1/2 | 0/0 | 58/43 |

The preregistered matched contrast on coupled faults reduced false confirmations by 2.08 percentage points, with a 95% paired whole-start bootstrap interval of −4.86 to 0.00 points for History minus Independent. Shifted appearance gave −3.13 points [−7.29, 0.00]. Three false confirmations per group give limited evidence. Inaccurate acceptances fell by 64.58 points [−72.22, −56.94] and 77.08 points [−84.38, −68.75]. All 64 and 53 physical hits then went unconfirmed. Under nominal sensing only 2 and 6 physical hits were unconfirmed.

The looser 3.5 mm terminal veto alone retained 93/73 inaccurate registrations on the small fault. The tight 1.5 mm terminal veto retained 1/0. Under increased noise alone, tight lost 6/5 true confirmations and added 12/10 false holds. History lost no true confirmations, with one added false hold on matched start 34. The combined noisy small fault still passed three inaccurate registrations through History. One coincided with a real shifted-appearance hit. Agreement is evidence with an explicit failure mode.

## When feedback is late or absent

The 80 ms budget applies to packet arrival after the final depth exposure. Every reviewer needs the latest synchronized measured pose. The command can never replace a failed or missing measurement.

| Intervention | History true confirmations | History added false holds against Independent | What changed |
| --- | --- | --- | --- |
| One earlier yaw glitch | 62/47 | 0/0 | The remaining votes and final measurement passed |
| Only the request biased | 0/0 | 93/74 | The request incorrectly vetoed accurate frames |
| Missing request | 0/0 | 93/74 | No independent held interval |
| Only final feedback present | 0/0 | 93/74 | The terminal checks kept 62/47 confirmations |
| 40 ms delay | 62/47 | 0/0 | Immediate History withheld all and added 93/74 false holds |
| 120 ms delay | 0/0 | 0/0 | Both reviewers timed out at 80 ms |
| Missing final measurement | 0/0 | 0/0 | Both waited 80 ms without a final reading |
| Failed final measurement | 0/0 | 0/0 | Both withheld on failed status |
| Final clock skew of 20 ms | 0/0 | 0/0 | Both withheld on the 8 ms alignment check |

For the four rows where both reviewers withheld, zero **additional** false holds conceals a real availability cost. Relative to nominal sensing, each intervention lost 93/74 accurate frame decisions and 62/47 true confirmations. For the rows with only the log or earlier history unavailable, those same losses arose only from the additional check.

## Single-thread timing

The values below are median and 95th-percentile CPU milliseconds on the same four decoded observations of matched start 143. The veto includes input checks, synchronization and the measured-pose lever arms. The combined columns rerun a single decision. A veto can skip the optical computation. The accelerated variant uses [one selected transform](../witness_layout/single.py) and a small precomputed rotation bank. Accepted decisions and selected measurements had to match the archived reference exactly.

| Observation | Veto only | Independent | History | History with accelerated optical review |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 0.146 / 0.395 | 199.632 / 219.050 | 208.791 / 229.245 | 174.945 / 193.803 |
| Moved | 0.287 / 0.488 | 209.632 / 230.583 | 203.538 / 241.437 | 180.685 / 198.174 |
| Coupled | 0.341 / 0.498 | 215.788 / 234.708 | 0.339 / 0.445 | 0.334 / 0.474 |
| Common | 0.155 / 0.445 | 215.106 / 248.668 | 233.006 / 249.665 | 183.212 / 200.836 |

These are 100 timed veto evaluations and 12 paired repetitions of each combined path per observation after warm-up. They exclude simulation, image acquisition, packet arrival, decoding and file I/O. The diagnostic exporter still computes the original optical control when withholding a new reading so reviewers can inspect the difference. The timings describe the conditional decision path in [the benchmark](bench.py). No rover latency or control-loop guarantee follows.

## Input-order audit

The original comparison is preserved at `1a6d7c1` with [its own measured digests](INITIAL_SHA256SUMS). During a separate input check, three packets with acquisition stamps 9904, 9904 and 9932 ms earned three votes. The packets had distinct sequence numbers. At the shortest permitted exposure spacing of 8 ms, one acquisition stamp could match two adjacent images.

The [updated check](tracking.py) requires strictly ordered, disjoint acquisition intervals for all eligible measurements, even with clock uncertainty. It also requires the sampled interval to be inside the held request before accepting its vote. Failed packets and packets that arrive after the decision deadline cannot add evidence. The repeated-stamp example now raises a recording error.

The original study used 20 ms spacing. The complete new simulation at `97ea128` reproduced all 312 physical requests, measured image digests, telemetry interventions, successful and withheld decisions and numerical score arrays. The demonstration episode and the quick replay also matched exactly. The archive identities changed with the update to the reader. These reruns are the same paired starts and supply no additional statistical evidence.

For a comparison independent of archive recipe identifiers, compute SHA-256 over the canonical JSON array of ordered rows in each group. The original and updated runs agree on all three values.

| Group | SHA-256 of ordered measurements and decisions |
| --- | --- |
| Matched | `ae087261592cdada974dac6fc4db214587fea672dcfc65fc7ea6f4e63229d93c` |
| Shifted appearance | `e263e86b1287bce36d3783831bff75f50e752d6d55774b2a66d7098c5b6aef4d` |
| Non-target | `18cdd113e587c8e1e92edd9cf7c8b149a74b83e1a0156132e05438f49eb86737` |

```sh
python - "$r" <<'PY'
from pathlib import Path
import sys
from rover_replay.records import canonical, digest, parse
root=Path(sys.argv[1])
for part in ('matched','appearance','negative'):
    groups=sorted((root/part).glob('group-*.json'))
    rows=[row for g in groups for row in parse(g.read_bytes())['rows']]
    assert [r['index'] for r in rows] == list(range(len(rows)))
    print(part,len(rows),digest(canonical(rows)))
PY
```

## Practical interpretation

The logged controller request is useful as a low-cost additional veto **only when the log is independent**. Real joint error, compliance, load, clock drift or unsettled motion can create the same discrepancy as a bad encoder. Establish an independent timestamped source and its normal residual distribution on a stationary instrumented bench before considering thresholds. If the actuator and encoder share their reference, keep a direct check against an independently observed surface. A successful closed-loop placement cannot be inferred from a command.
