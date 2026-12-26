# Can agreement between frames recover a closer surface?

The earlier [view-dependent display test](../views/RESULTS.md) removed almost the entire close outcrop at illustration view 35. Here we require the same support as the unfiltered 4 cm voxel map. Estimate depth by revisiting individual source images' measured geometry before their samples were merged. Test only original procedural terrain. Retain the old maps and overlays.

## Development observations

Two development sites motivated this comparison and will never enter fit or evaluation. At seed 2027 view 35, 17,605 close reference pixels have disparity above 95 px in the query. Earlier cameras could have observed those surfaces at a greater distance. The raw nearest per-frame hit and naive confidence weighting were both unreliable. The latter sometimes selected a confidently supported background, behind the intended foreground. Seed 4291 supplied three more development close-ups. Candidate rules and thresholds were explored on these two sites.

## Fixed comparison before fitting

Use seeds 4303, 4317, 4331, 4339 for fitting. Use 4349 and 4357 to select epochs. Evaluate 4373, 4391, 4397, 4409, 4421 only after sealing the estimator. Use the first 64 measured stereo pairs of the original 84-frame dolly. Keep the prescribed reference cameras, true surfaces, colors and future frames out of map construction. Use estimated left-camera poses, reciprocal stereo and the same fused source depths as the earlier 4 cm display.

For each site, place three close inspection cameras at the three earliest of the six generated main boulders by scene depth. Aim horizontally with inward-facing rock views at yaw ±0.65 rad. Set back 1.15, 1.50 and 1.85 m from the centre-line rock entry. Raise the camera to at least 0.25 m above the terrain at its origin. Report skipped positions inside a different rock and failed maps. Scene parameters are used to place the synthetic cameras only. Inference receives the requested rigid camera transform and mapped geometry. Reveal the target depth only after constructing all candidates.

Keep **every original nearest hit** and add no hit elsewhere. Only propose changes where the original estimate is at most 3 m axially and at least three source frames have projected geometry at the pixel. Preserve the original estimate otherwise. Compare the original voxel map, nearest unmerged disks, per-frame lower median, unrestricted and foreground-constrained weighting, several foreground consensus rules and local median controls. Fit both a global and per-ray mixture with bounded adjustment to identical examples. Use up to 16,384 uniformly sampled eligible hits with finite reference per query. Select by absolute disparity error. Do not train on or exclude a particular occlusion class. Keep measured maps unchanged. No future-view or driving inference.

## Checks

Compare the same projected pixels with finite reference axial depth at most 2 m. Primary metrics are mean absolute disparity error and the fraction over 1 px or 10% axial difference. Also report axial MAE in centimetres, fraction over 5 cm, coverage of finite close surfaces, overall visible-surface error and failure cases. Pool counts and sums within a site, then average equally across sites.

Prefer the learned estimator for offline inspection only if it lowers mean close disparity MAE against **every** control, wins at least four of five sites against both the original and the front-consensus rule, does not increase close failure rate versus the original or median, and does not increase full finite-surface MAE over the original. Separately assess the analytic front rule against the original and unweighted median on both primary close metrics. Neither decision can pass without five usable evaluation sites. Report losses even if the site means improve.
