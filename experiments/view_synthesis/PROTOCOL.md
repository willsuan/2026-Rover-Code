# Can a single stereo exposure predict another camera view?

Select using only sections 21 and 22 of the [Devon Island traverse](README.md). Freeze the inputs, competing methods and scoring procedure before running on 08. That section is from the same platform and traverse. It is a test of transfer across location with shared calibration. It contains neither CU rover motion requests nor independent dense depth.

## Data boundary

Compute adjacent relative transforms with a stereo tracker using gradient descriptors throughout. Reject timestamp gaps over 3 s and preserve missing intervals. The expected camera model uses a fixed calibration throughout a section. No reference positions, attitude measurements, target imagery or target pixel statistics enter inference. A supplied pose can itself encode information from the future. Therefore report two **separate** comparisons.

* Conditional reconstruction is given the transform estimated using both exposures. It isolates a question about image formation for a candidate motion. Pose errors and correspondence selection are shared with this estimate.
* Prior prediction repeats the most recent valid increment without seeing the new frame or time delta. Score all upcoming intervals of at most 3 s when that prior is available, even if odometry fails on the new frame. Record availability explicitly. The scoring harness can see elapsed time to exclude discontinuities.

The current stereo pair supplies an initial disparity map. Require mutual consistency to 1 px on the left grid, local patches with valid boundaries and usable positive scale. Form local intensity, contrast, disparity range, support and epipolar correlation features, followed by six features of the proposed movement. All contenders that displace a point use the same projected support for the entire admissible ±1 px segment. Intensities are raw grayscale on a 0–255 scale.

## Fit and select

Use 1,536 sampled points per training or development pair before the common projection filter, keyed by 711931 and source index. The final evaluation uses a fixed grid. The supervision is the next image itself. During training, sample the projected intensity at nine offsets from −1 to 1 px and use piecewise linear interpolation between samples. For evaluation, project the predicted offset directly and perform bilinear interpolation on the native image.

* Compare copying the previous image, inverse warping by rotation only, fixed stereo disparity, a 25% blend with the four direct neighbours, and the same blend with a locally fitted correlation peak. Unsupported rotation-only pixels use the copy baseline.
* Fit a robust linear intensity residual and log error scale. Use six reweighting iterations and one global scale adjustment, all on the fit partition.
* Train three small networks. Each uses two 32-unit source layers and a bounded disparity head. The full model incorporates motion in a further 32-unit layer for local contrast attenuation, a bounded brightness residual and a positive Laplace scale. The same point cannot acquire different disparity corrections in two candidate poses. Test a version without disparity corrections and a version with the motion features removed. These learners have no mechanism to add points in unseen regions.
* Use seed 2909, batch size 4,096, AdamW, initial rate 0.003, cosine decay to 0.0001 in 20 epochs. Train a smoothed Laplace negative log likelihood plus 0.12 times squared disparity offset. Select the minimum ordinary development negative log likelihood. Keep fitted means and scales for normalization. Export plain numeric parameters and check independent NumPy inference against the selected history.

## Endpoints

1. For **each eligible interval**, trace source points at a four-pixel spacing in each axis. Measure mean absolute intensity error (MAE) at their predicted landing coordinates. These are the same source IDs but the predicted optical coordinates may differ between methods. Report per-frame RMSE, frequency of errors over 16 levels, mean absolute error in the lowest predicted scale half, Laplace negative log likelihood and central 90% interval coverage. The fixed methods share a heuristic scale proxy. The nominal interval extends ±log(10) times the scale. Neither this scale nor a successful photometric match certifies range, geometric confidence or free space.
2. On every fourth interval starting at zero, use all eligible source pixels. Bilinearly distribute each prediction onto the full target grid. Use the nearest appreciably supported layer to reject distant contributors. Require a summed weight of 0.1. Compare on the **identical target pixels** covered by every image, with the size of this intersection. Also report per-method support and total image MAE with missing areas carried from the last frame. The display and any geometric consumers must keep the holes separate. If there is no common support, record the lost exposure and do not fabricate a score.
3. Average metrics over exposures without weighting by usable pixel count. For the paired differences, draw 4,000 resamples of consecutive 32-interval blocks with replacement (seed 916), preserving paired observations and all remaining exposures in the last block. Interpret the percentile ranges descriptively on this route. They do not account for longer correlations or the choice of several comparisons.

The central comparison is the full network versus the robust linear model in the conditional fixed-pixel MAE and the separate prior-only score. Check whether the subpixel head helps relative to the appearance-only model. Always retain the plain stereo, rotation and copy comparators. Use the entire canvas with carry as a coverage sensitivity check. Never infer physical depth accuracy or closed-loop performance from image quality alone. Any later revisions after evaluation need fresh data.

## Commands

Complete the [training cache](README.md) first. The reported host recipe uses one training thread and the same CPU libraries for both runs. The second training pass can take the same commands with `--verify` to check every parameter and training record. GPU training is a separate comparison.

```sh
for arm in linear full appearance static
do
  python -m view_synthesis.train "$R/points" "$R/models/$arm" "$arm"
done
python -m view_synthesis.evaluate "$DATA" "$R/conditions" "$R/points" "$R/models" "$R/dev" dev
python -m view_synthesis.conditions "$DATA" "$R/conditions" test
python -m view_synthesis.evaluate "$DATA" "$R/conditions" "$R/points" "$R/models" "$R/test" test
python -m view_synthesis.conditions "$DATA" "$R/conditions" test --verify
python -m view_synthesis.evaluate "$DATA" "$R/conditions" "$R/points" "$R/models" "$R/test" test --verify
```
