# A swept path recovered useful choices and still missed strikes

**Simulation only. The primary comparison failed.** One fixed suspension check increased useful forward choices by 39.60 percentage points [37.50, 41.70] on fresh nominal scenes, with fewer holds. It selected one strike where the comparison had zero. It selected three additional strikes under altered lag and grip. Keep both the improvement and the failure when interpreting this result.

[Protocol](PROTOCOL.md) · [Geometry](geometry.py) · [Frozen reports](../locks/suspension.json) · [Independent recount](audit.py)

## What changed

The existing reader predicts seven two-second drives. The original geometric veto samples a strip around each suspension link. The alternative measures whether an elevated stereo cell is near the **segments** traced out by either front suspension end. Both use the same adaptive planar path. A frozen contact predictor applies its original cutoff, then endpoints are ranked by the same position and heading cost. An unsupported drive always stays unavailable.

On 3,072 new calibration starts, 402 had at least one strike. Take the fourth smallest minimum score from those starts, scoring an unsupported strike as one. Admit strictly below that value. This 1% rule concerns admitting **any** strike on a positive start under exchangeability. It does not promise a collision rate per hour, per route or under a shift. The cutoffs were 0.01332327 for the strip and 0.55277019 for the sweep. The original separate risk cutoff stayed at 0.000753694. The wheel-free study has its own frozen risk cutoff and geometric calibration. The score scales differ.

All 7,168 physical starts were generated twice with seed 739183. Calibration was disjoint from the test. The 1,024-start shifts each reuse matching draws from the 2,048 nominal test starts. Seven continuations per start give **50,176 restored physical trials**. Camera interventions reuse outcomes. The original scene sampler, steering menu, camera mount, suspension geometry, simulated lag, tire contact and thresholds are approximations. No physical rover data enters this comparison.

## With measured wheel rates

Counts below are for the forward goal. Useful means within 50 mm of the best strike-free continuation under the registered cost. Arrival means within 150 mm and 15° without a strike. A hold counts against both measures. An exposed start is one where at least one admitted drive struck, whether chosen or not.

| Nominal check | Options admitted | Exposed starts | Useful | Arrived | Held | Selected strikes |
|---|---:|---:|---:|---:|---:|---:|
| Strip, original level | 1,653 | 1 | 373 | 246 | 1,351 | 1 |
| Strip, recalibrated | 2,101 | 1 | 449 | 297 | 1,250 | 0 |
| Poses only | 7,043 | 1 | 1,265 | 829 | 396 | 1 |
| Swept segments | 7,003 | 1 | 1,260 | 828 | 402 | 1 |
| Sweep and motion alarm | 6,909 | 1 | 1,245 | 815 | 424 | 1 |
| Sweep and affirmative motion match | 5,570 | 0 | 1,022 | 659 | 748 | 0 |

The registered contrast used the recalibrated strip. The sweep gained 817 useful choices and lost six. The pose-only diagnostic made five more useful choices than the continuous sweep. On the four offset goals together the sweep made 5,142 useful choices and selected one strike, compared with 2,007 and one for the recalibrated strip. The paired 95% intervals use 4,000 resamples of complete starts. Reported intervals here are for the nominal comparison. Camera swaps induce block dependence and are described by their exact counts.

The sweep and the strip both admitted the same striking option on nominal start **1334**, zero-based option **5**. The strip admitted option 2 and ranked it first. The sweep vetoed option 2 and selected 5. Its contact score was 0.000581 and its sweep score 0.3841. The camera history offered too little motion for confirmation. This is a case where the exact number of exposed starts stayed the same but the choice among them mattered.

| Shift and check | Useful | Arrived | Held | Selected strikes | Exposed starts |
|---|---:|---:|---:|---:|---:|
| Opposing steps, original strip | 148 | 85 | 773 | 1 | 2 |
| Opposing steps, recalibrated strip | 176 | 99 | 728 | 2 | 3 |
| Opposing steps, sweep | 419 | 238 | 436 | 1 | 2 |
| Opposing steps, affirmative match | 342 | 198 | 561 | 1 | 2 |
| Lag and grip, original strip | 291 | 33 | 579 | 2 | 2 |
| Lag and grip, recalibrated strip | 337 | 36 | 517 | 2 | 2 |
| Lag and grip, sweep | 656 | 71 | 165 | 5 | 6 |
| Lag and grip, affirmative match | 542 | 60 | 330 | 5 | 6 |

The lag and grip shift had 76 positive starts. The nominal sweep exposed six of those 76. The motion check tests consistency between images and past motion. It cannot confirm that a two-second planar forecast remains valid under different dynamics.

## Without wheel rates

The [gyro mixture](../missing_rates/RESULTS.md) infers motion from yaw rate and past requests. Its independent check ignores that inference. It either uses the earlier rigid strip or sweeps a second path from a fixed ten-tap command response. Neither check may override the other's veto. Keep both original support tests, even with the new path. No calibration memory or measured wheel rate was used. This is a secondary result.

| Nominal estimated path + independent check | Admitted plans | Useful | Arrived | Held | Selected strikes |
|---|---:|---:|---:|---:|---:|
| Original strip + rigid, previous levels | 29 | 7 | 2 | 2,021 | 0 |
| Strip + rigid, recalibrated | 22 | 6 | 2 | 2,028 | 0 |
| Sweep + rigid | 28 | 7 | 2 | 2,022 | 0 |
| Strip + filtered commands | 1,496 | 358 | 252 | 1,420 | 0 |
| Sweep + filtered commands | 4,470 | 921 | 598 | 753 | 0 |

Replacing both checks gained **44.68 points** [42.53, 46.88] over recalibrated strip plus rigid. There were 270 useful choices, 156 arrivals and 622 holds with changed steps. There were 490 useful choices, 57 arrivals and 329 holds with changed lag and grip. None of the three panels admitted a striking option under this pair of checks. The nominal improvement was dominated by replacing the second veto. Neither check protects against a shared bad exposure.

## What a wrong camera does

Deliberately bypass exposure identity and rotate the complete image and disparity stack by one start in each original block of 32. The visual input now describes a different scene. Nominal physical outcomes remain bit-identical.

| Diagnostic | Selected strikes | Exposed starts | Held |
|---|---:|---:|---:|
| Recalibrated strip | 49 | 66 | 1,238 |
| Sweep | 85 | 166 | 428 |
| Sweep plus motion conflict veto | 3 | 5 | 1,990 |
| Sweep requiring affirmative motion match | 0 | 0 | 2,048 |
| Wheel-free sweep + filtered commands | 66 | 108 | 734 |

The [motion monitor](../association/RESULTS.md) flagged 1,971 substituted histories and left 77 unresolved. Requiring a positive match refused all 77. On clean nominal views it flagged 27 and left 405 unresolved. Blank and center-clipped inputs triggered holds on every start for every method. A correct history combined with the wrong depth frame is a further failure mode this motion test cannot see. Keep exposure identity, time records and independent vetoes even when learned checks appear successful.

## Repeat

[The batch functions](../cluster/envelope.sh) operate on the [simulation environment](../cluster/README.md). Run `run_suspension_draw` once to create paired data and verify it. For `run_suspension_panel` supply the panel, draw category, corresponding draw digest, original model category, original calibration category, rate model, rate calibration, association model and association calibration. Calibrate first. On other panels append the new calibration category and digest. The four sensor conditions use the same test draw. Put each unpacked result in its own folder under a common root, including `calibration`.

```sh
PYTHONPATH=experiments python -m action_latents.envelope.audit /path/to/results
```

The two runs of every panel matched on Alpine. The independent NumPy recount verified all **732,160** five-goal decisions, geometric levels, paired nominal benefit intervals and the failed primary criterion. It includes calibration and all camera diagnostics. On one CPU worker the nominal pass took 16.77 seconds for the wheel-free paths, 17.06 seconds for the measured paths and monitor, and 2.18 seconds for evaluation. These are batch totals, including data handling. No actuator, robot timing or onboard clearance claim follows.
