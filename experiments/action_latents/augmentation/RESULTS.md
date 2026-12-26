# Reflections helped. The generated targets added little.

[Protocol](PROTOCOL.md) · [Development results](SELECTION.md) · [Selections](../locks/augmentation.json) · [Camera generator](../imagine/RESULTS.md) · [Held identities](../locks/followups.json)

On 2,048 simulation starts, replacing reflected camera targets with rectified-flow samples gained **one useful drive**. The paired change was +0.049 percentage points with a 95% interval of 0.000 to +0.146. The primary improvement criterion required a strictly positive lower bound. These predictions also did about as well when the generated view was deliberately taken from a different command.

## Same starts, goals, model width and update count

| Future training target | Endpoint, mm | Strike Brier | Useful | Terminal | Strikes | Holds |
|---|---:|---:|---:|---:|---:|---:|
| Original ensemble | 31.459 | .01999 | 361 | 246 | 0 | 1,398 |
| Reflected example | 30.786 | .01816 | 371 | 252 | 0 | 1,377 |
| Reflected plus noise | 30.783 | .01799 | 370 | 250 | 0 | 1,374 |
| Conditional mean | 30.779 | .01802 | 370 | 251 | 0 | 1,377 |
| Eight-step flow | 30.788 | .01806 | 372 | 252 | 0 | 1,373 |
| Flow from a different command | 30.784 | .01803 | 370 | 251 | 0 | 1,378 |
| Joint brightness model | 30.798 | .01808 | 371 | 252 | 0 | 1,376 |

The secondary contrast of mirror versus original changed endpoint error by −0.673 mm [−0.911, −0.444], Brier loss by −0.00183 [−0.00292, −0.00074] and usefulness by +0.488 percentage points [+0.098, +0.928]. Flow versus mirror changed endpoint error by +0.002 mm [−0.025, +0.029]. The experiment kept the physical outcomes fixed. All modified arms saw the same reflections. These 4,000-resample intervals count whole starts and are unadjusted for exploratory contrasts.

## Transfer and faults

| Stress | Starts | Original useful / strikes | Mirror useful / strikes | Flow useful / strikes | Flow holds |
|---|---:|---:|---:|---:|---:|
| Opposing steps | 1,024 | 128 / 0 | 139 / 0 | 140 / 0 | 778 |
| Lag and grip | 1,024 | 261 / 0 | 267 / 0 | 267 / 0 | 603 |
| Missing center | 2,048 | 0 / 0 | 0 / 0 | 0 / 0 | 2,048 |
| Camera loss | 2,048 | 0 / 0 | 0 / 0 | 0 / 0 | 2,048 |
| Wrong camera history | 2,048 | 277 / 31 | 279 / 31 | 280 / 31 | 1,398 |
| Biased gyro | 2,048 | 388 / 2 | 392 / 2 | 393 / 2 | 1,318 |

Use reflection as the inexpensive comparison in a future independent study. Keep invented views for labeled visualization and distribution tests. The [runner](../cluster/augment.sh) trains on three seeds per new arm and applies separate thresholds from a common 3,072-start calibration panel. No synthesized frame replaces a sensor measurement during inference.
