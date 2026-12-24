# Can two real exposures repair an interval without images?

The [steering trials](../../camera_tracking/RESULTS.md) use commanded left and right speeds and a gyro while images are missing. The first new exposure also lacks an adjacent predecessor. The following test keeps those estimates and decisions unchanged up to receipt of the new frame. It asks whether one pair on either side of the gap can supply a correction to accumulated horizontal position.

## Measurements and splits

Use the [existing simulated camera](../profile.py), initial measured up, continuous calibrated 50 Hz gyro and the issued side commands. Assume neither wheel returns nor an external position fix. Keep both 192 × 120 eyes. At the last good frame cache its **own** pixels, not a view from a later time. Recover only on a subsequent image after one to twelve missing 100 ms exposures. Report a displacement correction when received. Never fill a missing image, revise a past command, smooth with future samples or treat a correction as a 100 ms velocity.

Use [independently drawn physical scenes](../scene.py) with seed 986621. Use 986627 only for pipeline checks. Draw 4,096 training motions with varied grip, commands, optics and gap lengths. Use 512 separate motions for development. No motion from the [older studies](../../ground_motion/PROTOCOL.md) supplies a target. Draw the first endpoint between 0.5 and 2.6 s. Each pair is produced by advancing the physical plant. Store only the endpoints, up, gyro, demands, endpoint times, and a **separate** reference translation. A simulated 414 mm base height on level ground comes from the earlier fixture. No exact terrain, mount noise, wheel state or latent simulation parameter may enter the estimate.

Test on 1,024 new combined motions with eight missing exposures, giving 900 ms between images. Repeat the first 512 with dust-like contrast, periodic bands, weak optics and a changed mount. Also probe textureless frames and different gap lengths. Do not pool these repeated trials. The primary comparison is the change in mean horizontal displacement error from the existing learned command-and-gyro method to the variant selected on development. Count refused corrections as unchanged estimates. Report paired 95% intervals from 4,000 draws of motions, median, 95th percentile, worst, count over 80 mm, improvements, regressions and large new misses. Include the stronger and weaker references even when a method fails.

## Design to compare

1. Integrate the existing no-encoder motion estimate from completed requests and measured rotation. This is exactly what the active camera observer uses while an endpoint is absent.
2. Estimate translation on a ground grid using accumulated gyro rotation, the nominal camera transform, a measured motion prior, overlap-masked image correlation and local peak refinement. Start with the left eye. Compare evidence from both eyes. Test for agreement, texture, visibility and distinct peaks. Include a guarded rule that can fall back to the prior.
3. Fit a small reliability model on registration diagnostics and the prior. Bound the learned adjustment to the interval between the two-eye proposal and the prior. Include a single fitted weight to distinguish learning a better average from using observation quality. Freeze the choice on development before reading held-out results.

The optical estimate can be wrong in relief, shadows or repetitive patterns. An improvement here is a displacement result. Test driving separately with a predeclared comparison on new roads. No new motion command authority is implied.
