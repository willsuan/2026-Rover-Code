# Stationary surface support

[Earlier comparison](CONSENSUS.md) · [Recorded setup check](../../tools/rover_lab/camera_setup.md)

The normalized model warned on 11 of 256 blank-substrate exposures from the earlier comparison. Those 11 and their paired views are now development data. Vignetting, sensor noise and a visible vehicle edge can supply some intensity variation without useful texture on the floor.

Before interpreting any of the four stationary scores, subtract two Gaussian smoothing levels (1.25 and 4 px). Compute the within-tile standard deviation on the same 91 tiles. Count a tile with more than two intensity levels of variation in both cameras. Require at least 24 tiles, four rows with three or more, and six columns with two or more. This is a distribution-of-texture check. It cannot tell a valid match from an alias.

Use 192 new scene keys 8192–8383 from the original seed. Keep the new check separate from the previous results. In each fixture render normal, raised, pitched and combined lift and pitch on each of the two textures, plus the original blurred versions, a weak irregular texture, a blank substrate and blank with extra noise. Compare explicit warnings and unknowns for the normalized model, before and after screening for texture. Count all 192. The goal is to withhold blank views without giving up valid textured observations. No tuning on the new views.

## Fresh comparison

| Condition | Paired exposures | Withheld by screen | Warnings before → after | Unknown after |
|---|---:|---:|---:|---:|
| Normal on gravel or stripes | 384 | 0 | 5 → 5 | 0 |
| Raised on gravel or stripes | 384 | 0 | 383 → 383 | 1 |
| Pitched on gravel or stripes | 384 | 0 | 384 → 384 | 0 |
| Combined change | 384 | 0 | 355 → 355 | 0 |
| Weak, irregular texture | 192 | 0 | 4 → 4 | 0 |
| Blur with registration error | 384 | 6 | 65 → 64 | 310 |
| Blank | 192 | 192 | 13 → 0 | 192 |
| Blank with additional noise | 192 | 192 | 21 → 0 | 192 |

Across 2,496 exposures from 192 fixtures, blank surfaces are all declined, including 34 formerly flagged as a possible change of mount. The only additional refusal of a warning on a textured exposure is one of the blurred stripes with no injected mounting change. The reader withholds the entire plane section when texture is insufficient. This screen cannot diagnose blur. For example, 64 blurred views still generate a discrepancy. A target survey and a sharp stationary view address different sources of error.

With the [experiment dependencies](README.md) and the pinned profile, run `python -m ground_motion.visibility_run run/surface-support.json`. Repeat with `--verify`. Report SHA-256 `cfa38ae4936ff9a3518bef1a0fe2a9b8ad98245b74e789c63bd273e3424b4111`.
