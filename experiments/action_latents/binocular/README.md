# Development-only stereo pilot

This separate branch saves an exploratory replacement for the stereo noise model. Render a rectified pair in the same simulation at 384 × 240 with surface-fixed texture, illumination, shadows and independent readout noise. Estimate reciprocal disparity from these two RGB views. Sample on the existing odd pixel centers and retain an explicit zero for rejected observations. Neither the matcher nor the left/right check receives true depths.

Three local tests exercise a known positive disparity, blank frames, image dimensions, deterministic but eye-specific noise and reconstruction from a simulated rig. Run `python -m pytest -q experiments/action_latents/binocular` in the original offline environment after sourcing `experiments/action_latents/cluster/runtime.sh`.

The informal pilot used the first 48 development starts and inspected only the first 82 sampled rows. Three-way matching on raw views found depth for 95.99% of finite reference points there. Of accepted matches at those points, 0.96% missed by over a full-resolution pixel. 3.01% of all accepted matches lay outside finite reference support. These are equal-start means on this fixture. The original synthetic observations do not use this matching pipeline.

Historical RGB in the pilot still came from the previous renderer. No future outcome, held comparison, calibration or CU camera validation was attempted. Keep this branch out of the main evaluation. A future comparison needs consistent RGB histories and right exposures, weak texture, exposure and alignment faults, fully separate scene seeds, strict independent vetoes and a count of false clearances.
