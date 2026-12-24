# Do longer feature tracks improve stereo positioning on recorded terrain?

[Earlier stereo tests](../README.md) · [Learned appearance comparison](../../view_synthesis/RESULTS.md) · [Low-rate simulator](../../keyframe_motion/PROTOCOL.md)

In the simulator the camera sees a known mount, command history and a gyro. The Devon Island stereo rig has a different baseline, scene scale, field of view and motion. No commands and rate samples from our simulation will be made up for these recordings. Test the underlying idea of using multiple observations of the same terrain with a **full six-degree-of-freedom stereo estimate** on the actual calibrated images.

## Sources and split

Use the University of Toronto [rover traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), its 512 × 384 rectified stereo images and published logs. These are public research data from a pushcart. Cite P. Furgale, P. Carle, J. Enright and T. D. Barfoot, [The Devon Island rover navigation dataset](https://doi.org/10.1177/0278364911433135), IJRR 2012. Keep the source images outside the checkout and out of redistributable reports.

Use sections 22, 21 and 08 only for development. They have already been inspected for stereo odometry, cue failures or view synthesis. Use **sections 20 and 12** for new outcomes. Among the earlier complete sections in the image timestamp log, these are the two with no adjacent time gap exceeding the existing three-second exclusion rule. Selection uses only section boundaries and timestamps. Keep every step, pause and refusal. These are two more sections of the same traverse, so do not assume independent hardware, weather, calibration, camera height or driving style.

## Test

Keep the earlier RootSIFT descriptor, matching, disparity, scale and validity checks and 1,150-feature limit. Reproduce the original two-frame estimator with those correspondences. Join matching observations by identical feature on the intervening image. Compare an adjustment using full landmark coordinates on pairs with a rolling adjustment that also shares longer tracks. Let candidate development show whether a long observation should move several earlier internal poses. Export only the current position and attitude. A previously issued estimate never changes. If the original observer loses tracking, break the chain and begin a fresh window. Do not connect disconnected parts with an absolute fix.

Keep the calibration fixed. The optimizer may see only the image measurements, their order, the existing stereo estimate and camera model. No GPS, inclinometer, commanded motion, solar sensing or surveyed initial attitude enters the visual estimator. Seal numerical decisions before scoring. Apply the survey orientation once at the start solely for the unaligned position comparison. Use the earlier independent tilt filter as a separate secondary check where the chain is complete.

First compare on prior recordings and predeclare the choice and rejection conditions before measuring either reserved section. Include any failures and runtime costs. Record whether the baseline and all candidate trajectories remain connected. For a broken chain report coverage and connected metrics only. Compare 3D and horizontal terminal error on intact trajectories and absolute chord-length error at 1, 5, 10 and 25 m. Summarize the 95th percentile of 10 m errors per section as the main local measurement. Also report absolute path error using the same initial attitude and origin with no scale or orientation fit. Windows overlap. Do not count them as separate independent experiments.

For a positive result require lower 95th-percentile 10 m error on **both** new sections, no lost coverage and no increase in median 10 m error. An operational recommendation also requires both horizontal terminal errors to improve and completion of the timed replay. Neither accuracy on this cart nor a timing measurement on a development laptop demonstrates suitability for CU hardware.
