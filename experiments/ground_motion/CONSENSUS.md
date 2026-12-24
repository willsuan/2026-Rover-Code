# Stationary alignment with limited tile leverage

[Original experiment](MOUNT.md) · [Pose survey](../../ros2_ws/src/rover_replay/rover_replay/mount.py)

The first calibration group exposed outlying fits on striped textures. Across its 256 unchanged striped views the original tiled fit had a median true plane error of 0.038 px but a maximum of 1.027 px RMS. A large gradient on a raised surface can still dominate many weaker measurements. Its cutoff when requiring agreement across both appearances was 0.521 px. That is comparable to the effect of moving the rig by 50 mm. The first calibration cases, including the deliberately revisited worst examples, are development data here.

## New comparison

Keep the original views, camera model, motion noise and diagnostic limits. Separate new index ranges under seed 450071. Use 4096–4351 to learn the distribution of ordinary residuals, 1024–1279 to fix the thresholds and 2048–2303 to score. No scene contributes to more than one split. Use only normal observations for fitting and calibration. Preserve the same deliberately undetectable cases. Compare on exactly the same image pairs.

1. **Tiled** is the previous robust intensity fit with a fresh threshold.
2. **Vote** estimates a local disparity adjustment and one common vertical shift. Remove local brightness offsets and eliminate the horizontal term before estimating the vertical one. Combine local constraints with bounded information per tile. Fit the plane to the resulting tile displacements with three robust updates and a weak prior on the two tilt coefficients. Repeat three times for each of two blur scales. Score by the same RMS disparity rule as the first comparison.
3. **Whitened** reuses the exact vote output. Model the four residuals in the plane coefficients and vertical shift with a robust mean and regularized covariance. This tests whether the orientation of the disagreement is informative, particularly when lift and pitch change together. Do not train on fault labels.

Fix a 97.5% order statistic for the maximum score across two texture repeats per informative calibration scene. Each method has its own cutoff, including the unchanged tiled method. The primary contrast is **vote minus tiled** in explicit warning rate over the same 50 mm lift and 45 mrad pitch conditions as before, with paired 95% intervals over scenes. Include all withheld cases, both textures, missed changes, abstentions, and false warnings. Include the distribution of error against true projected planes. Report the whitened score as a separate comparison. Do not select the preferred version by silently replacing the primary contrast.

This is an independent synthetic test of an inconsistency diagnostic. The same family of scenes and perturbations was used during design. No online telemetry, surveyed target or real clock enters the comparison. The earlier pose survey remains necessary for full calibration, including horizontal translation and yaw.

Before collecting the new calibration and test sets, the first comparison showed that semi-global stereo beat the tiled estimator on the main fault rate. Include this fourth comparator on the same fresh views, with its own calibration cutoff. The original vote versus tiled comparison remains primary. Each robust fit processes the surfaces in a fixed order, including on readback. The initial fit check caught an order-dependent difference of 1.39 × 10⁻¹⁷ in the covariance factor after JSON sorting. Preserve exact replay by specifying the summation order.

## What remained visible

On the 256 held-out scenes the geometric vote gave 97.75% warnings on raised and pitched rigs. The matched tiled baseline gave 93.95% and semi-global stereo 87.11%. The paired improvement over tiled was 3.81 percentage points (95% interval 2.54–5.27) and over stereo 10.64 points (8.59–12.79). The normalized score raised this to 99.90%, a further 2.15 points (1.07–3.42). The normalized score warned on 1.37% of unchanged views, compared to 1.56% for vote, 1.17% for tiled and 0.20% for stereo. All repeated conditions are clustered by scene in those intervals.

**The first tiled result did not repeat at the same absolute rate.** It used a 0.521 px cutoff. The new tiled calibration gave 0.348 px, versus 0.445 px for stereo, 0.257 px for vote and 3.187 in normalized units. Extreme calibration samples can change an upper quantile substantially. Compare methods across the same drives and repeat calibration on the actual imaging system before drawing conclusions.

The cells are **warnings / unavailable** per 512 pairs. Blank has 256 pairs. Other pairs fell within that method's reference limit.

| Setup | Semi-global | Tiled | Vote | Normalized |
|---|---:|---:|---:|---:|
| Unchanged | 1 / 7 | 6 / 0 | 8 / 0 | 7 / 0 |
| Raised | 426 / 7 | 450 / 1 | 489 / 0 | 511 / 0 |
| Pitch | 466 / 6 | 512 / 0 | 512 / 0 | 512 / 0 |
| Roll | 50 / 3 | 236 / 0 | 478 / 0 | 512 / 0 |
| Lift plus pitch | 2 / 6 | 6 / 2 | 15 / 0 | 489 / 0 |
| Vertical offset | 201 / 25 | 512 / 0 | 512 / 0 | 512 / 0 |
| Yaw | 3 / 10 | 7 / 0 | 10 / 0 | 9 / 0 |
| Forward | 2 / 6 | 3 / 1 | 9 / 0 | 11 / 0 |
| Soft | 138 / 64 | 73 / 427 | 71 / 430 | 75 / 430 |
| Blank | 0 / 256 | 0 / 256 | 11 / 245 | 11 / 245 |

The vote's 95th percentile RMS plane errors on nominal gravel and stripes were 0.045 and 0.101 px, compared with 0.076 and 0.205 for tiled. On gravel with lift plus pitch they were 0.181 versus 0.062 px. Regularization can hide an actual plane slope. A useful warning detector need not be a better estimator of a new mount. **Do not recalibrate from this score.** Eleven warnings on blank views motivate a separate support check before interpreting the comparison. For yaw and position use [surveyed targets](../../tools/rover_lab/camera_setup.md).

## Repeat

Use the [earlier setup](MOUNT.md). The normal metric needs NumPy and the simulations also need OpenCV and MuJoCo. The [reference file](stationary-rig-1.json) carries the calibration identity and coefficients, with no test data.

```sh
r=run/plane-consensus
python -m ground_motion.consensus_run "$r" fit calibration test
python -m ground_motion.consensus_run "$r" fit calibration test --verify
python -m ground_motion.rig_profile "$r" experiments/ground_motion/stationary-rig-1.json --verify
python -m pytest -q experiments/ground_motion/test_rig_check.py experiments/ground_motion/test_consensus.py tools/rover_lab/test_camera_setup.py
```
