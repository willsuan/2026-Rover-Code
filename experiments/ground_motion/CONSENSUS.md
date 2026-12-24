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
