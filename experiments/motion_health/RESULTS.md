# A response mismatch does not identify the faulty component

**Decision.** Keep the temporal score for offline triage. It cannot tell us that a particular sensor failed. A change in actuator response triggered it even when every measurement was correctly timed. Do not discard observations, switch controllers or authorize a retry based on the score.

## Independent, ordinary simulated drives

The [frozen protocol](PROTOCOL.md) uses 3,072 fresh healthy histories to set cutoffs, then 4,096 new drives with paired perturbations. All alert rates below are per two-second history. Sensitivity averages the four primary injections equally. Class proportions were selected for the experiment.

| Method | Healthy alerts | Bias | Encoder | 100 ms late | Frozen | Mean sensitivity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual thresholds | 0.93% | 46.4% | 100% | 32.0% | 41.3% | 54.9% |
| Quadratic discriminant | 1.00% | 88.7% | 100% | 71.9% | 44.5% | 76.3% |
| Pointwise network | 1.15% | 100.0% | 100% | 86.6% | 54.8% | 85.4% |
| Temporal network | 0.90% | 100% | 100% | 86.5% | 60.0% | 86.6% |
| Temporal plus hard examples | 1.15% | 99.9% | 100% | 86.7% | 59.9% | 86.6% |

The candidate's improvement over the discriminant was 10.35 percentage points (paired 95% interval 9.88 to 10.83). The improvement over pointwise pooling was 1.28 points [1.06, 1.49]. Hard-example training gave no clear gain, with an interval for ordinary minus hard of −0.13 to +0.15 points. Each method had its own 99th-percentile calibration cutoff. Similar observed false-alarm rates do not imply the same false-alarm rate on another vehicle.

The temporal candidate flagged 37 healthy histories. It caught all 4,096 large injected offsets of each kind. A two-second trace contains little evidence of delay at rest. On 3,541 histories with at least one nonzero request, the detector caught 3,537 delays and 2,449 freezes. On 555 histories with exclusively zero requests it flagged just eight of each, the same count as healthy. This distinction uses the request history, not an independent confirmation of motion.

| Intervention | Alerts | Histories remaining | Mean endpoint error on all | Mean on remaining |
| --- | ---: | ---: | ---: | ---: |
| Healthy | 37 | 4,059 | 2.03 cm | 2.00 cm |
| 100 ms late | 3,545 | 551 | 3.41 cm | 1.83 cm |
| Frozen | 2,457 | 1,639 | 7.54 cm | 2.29 cm |
| Smaller yaw offset, 0.03 rad/s | 3,096 | 1,000 | 2.82 cm | 2.60 cm |
| All readings 40 ms late | 936 | 3,160 | 2.43 cm | 2.38 cm |
| Yaw alone 100 ms late | 748 | 3,348 | 2.81 cm | 2.68 cm |
| Reversed encoder sign | 3,475 | 621 | 2.16 cm | 1.83 cm |

Remaining errors measure a selected subset. The experiment does not correct a measurement. It retains every original forecast and reports both denominators. Yaw-only delay detection was only 18.3%. No endpoint score is available for unflagged large bias or large encoder offsets because none remained.

## Stress with healthy sensors

These 768 matched histories per condition use independent physical draws and the same forward-approach commands. Only the mechanical and terrain conditions change. The reported endpoint errors apply to the adaptive forecast on unflagged histories.

| Condition | Healthy histories flagged | Rate | Remaining mean error |
| --- | ---: | ---: | ---: |
| Reference approach | 15 | 1.95% | 4.26 cm |
| Longer actuator delay and response | 768 | 100% | No histories remain |
| Low grip | 138 | 17.97% | 6.74 cm |
| Taller obstacles | 180 | 23.44% | 20.01 cm |
| Combined | 768 | 100% | No histories remain |

The detector learned a relationship among issued requests, wheel readings and yaw. Delay in the actuator chain breaks that relationship with no failure in the sensors. The high remaining error on taller obstacles also shows that this diagnostic cannot screen for future hazards.

**Implication for integration.** Distinguish issue, final-writer application, sensor exposure and arrival timestamps. Confirm each against an independent clock mapping. When those times are unavailable, keep both explanations open. A software acknowledgment does not establish when a motor produced torque.

The [example](README.md#inspect-a-passive-recording) has a 3.34 mm position error with nominal sensors and 54.82 mm after an injected yaw offset. The temporal score changes from 0.17 to 16.31 against a cutoff of 0.93. This single recording demonstrates the inspection workflow. All reported rates come from the full independent panel. Report and numerical scores reproduced byte for byte on recomputation.
