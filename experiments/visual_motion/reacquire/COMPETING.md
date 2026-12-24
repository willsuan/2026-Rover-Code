# Preserve a credible local match

The [wide search](WIDE.md) removed the only displacement over 80 mm on the original 1,024 motions. Replaying the first 512 with stripes introduced **two** errors of more than 400 mm. Both appeared to move about 420 mm and the wide match preferred close to zero motion. The same false match was sharp in both eyes and in reverse. Do not use the wider rule in a controller. Retain it as originally specified and keep all of its results.

The original [fixed spectral check](PROTOCOL.md) accepted an interior local peak on striped images 86 and 147. The selected estimator's errors there were just 1.8 and 9.8 mm. This motivates one change. **Never replace the selected estimate when the original unprojected fixed check accepts the local proposal.** Otherwise apply the existing wide rule unchanged. Inspect and count both accepted and vetoed corrections.

The 1,024 examples and their variations are now regression inputs only. Test the rule on the [low-progress and uniform comparison](WIDE.md) with the same 256 + 256 physical motions and grouped analysis. This secondary rule was specified after the original 1,024-motion replay and before looking at the wide stress outcomes. Do not interpret it as the original primary contrast.

Use a further independent check with seed 629371. Draw 2,048 combined physical motions, 900 ms gaps and the same time distribution as [the displacement study](PROTOCOL.md). Retain four views per draw. Use gravel, the original stripes, broad stripes and a crossed periodic texture. For broad stripes draw the wavelength uniformly from 18 to 42 texture pixels. For the crossed texture add a perpendicular sinusoid at 70% amplitude and 1.3 times the wavelength. Keep the residual random surface detail. Use 629387 only to check the pipeline. For the extra appearances compare the same simulated gyro, commands, bodies, start and end times. Report changes versus the development-selected model in each view, and jointly resample whole motions with 4,000 draws. Report the errors above 80 mm added and removed, improvement and regression counts, largest error and the number of local vetoes. Require zero new errors above 80 mm across these fresh views, and a reduction on low progress, to retain this extension for further offline study. No retuning after the new study.

## Independent check

The original wide check could agree with itself on a bad peak. Of its 38 replacements on **2,048 new motions × four appearances**, 18 made the displacement worse. All 18 crossed 80 mm. The local veto removed all 18 and preserved the 20 improvements. Those improvements span **five distinct motions**. Treat this as evidence about rare failures in these simulations.

| Mean error, mm | Earlier selection | Two-way check | Preserve local | Vetoes | Removed errors above 80 mm |
|---|---:|---:|---:|---:|---:|
| Gravel | 10.21 | 9.35 | 9.35 | 0 | 4 |
| Stripes | 12.58 | 14.75 | 11.99 | 12 | 5 |
| Broad stripes | 12.43 | 12.99 | 11.91 | 4 | 5 |
| Crossed | 12.91 | 12.88 | 12.36 | 2 | 5 |
| Combined | 12.03 | 12.49 | 11.41 | 18 | 19 |

Count individual views for threshold crossings and worst errors. Of 8,192 views, 24, 23 and 5 respectively were over 80 mm. The worst in each column was 562, 658 and 132 mm. The remaining five large errors came from four motions. The prior alone averaged 43.11 mm. Resampling whole motions, the fourth estimate minus the earlier selection averaged −0.626 mm with a 95% interval of [−1.323, −0.108] mm.

On the separate **256 low-progress motions × four views**, the veto cost one useful correction. The other 125 replacements improved their views, each removing an error over 80 mm. Eighteen large errors remained including one of 694 mm. Mean error fell from 66.28 to 18.78 mm relative to the earlier selection, a difference of −47.50 [−63.72, −31.95] mm. No replacement on the paired uniform controls, which averaged 12.92 mm. The rule meets the stated condition for **offline** investigation. A false match accepted by both checks, continuous drift, camera timing and the impact on steering still need separate tests.

[Try the four estimates on one recording](../../../tools/rover_lab/gap_review.md). See [reproduction commands](README.md). Comparison SHA-256 `a26d54564661a838cfeb98abaf66190f927da2a6d04a8e3a6cd702f4b17725d6`.
