# Stationary terrain estimation

A route can appear to clear an obstacle if only its nearest edge has been seen. Test whether a brief burst from a parked stereo camera can recover more of its extent without turning flat scenes into obstacles. This study concerns a static map for **offline** route proposal. It cannot detect people, prove a surface is passable, satisfy a moving obstacle deadline, or issue commands.

## Observations and labels

Use [the fixed generator](world.py) with seed 386127 and five 192 × 120 rectified disparity maps. The rover pose and terrain are identical across exposures. Photometric matching errors are simulated with independent disparity perturbations, holes and speckle. Mounting errors, disparity bias and binocular occlusion persist. Independent draws may overstate the gain from additional real images. Slot zero is the single-exposure comparator.

Project onto 48 × 52 grid cells with 5 cm spacing in a level frame centered at the body origin. Forward x runs from 0.50 m to 3.10 m and left y from −1.20 m to 1.20 m. Optical reconstruction uses one fixed nominal mount. Label each cell at its center using the highest simulated surface, including surfaces hidden from the cameras. A positive cell has height at least **82 mm**, matching the existing reference planner's heuristic. This value does not establish real clearance.

| Partition | Scenes | Use |
| --- | ---: | --- |
| fit | 12,288 | Optimize parameters |
| dev | 1,024 | Choose geometry rule, epochs and score cutoffs |
| test | 2,048 | Primary comparison |
| oblique | 1,024 | More rotations, different aspect ratios, cylinders and more domes |
| corrupted | 1,024 | Severe dropout, disparity noise, bias and mounting error |

Use the three evaluation partitions once with the same decision rules. No transfer of labels or true optics into inference. Seed 903127 is reserved for smaller software rehearsals and does not enter the estimates. The partitions are independent here. The five readouts in one scene are correlated.

## Comparators

1. Use the existing single-frame plane fit, two-ray cell median and neighbor check. Require four returns above threshold in the 3 × 3 neighborhood including the center. Retain nearby measured heights at least 72% of threshold.
2. Use the same rule on the per-pixel median of nonzero disparities, requiring two of five observations. Distinct angular rays and distinct exposures are counted separately.
3. Tune [216 geometric variants](analytic.py) on dev, maximizing total intersection over union. Use all supported returns with median or upper quartile heights, or local density-weighted 3 × 3 or 5 × 5 smoothing. Try six thresholds from 55 to 100 mm, two, four or six neighbors, and three contour treatments. Keep the first tie.
4. Train a width-eight network with two standard 3 × 3 convolutions. The primary method uses width 16, two residual connections and six convolutions with dilation 1, 1, 2, 4, 2, 1. Its receptive field spans 23 cells or 1.15 m per axis. Both operate on the same 16 measured channels. One head estimates relative height, the other outputs a score for clearing the 82 mm threshold. Scores are uncalibrated. Selection maximizes dev intersection over union over 20 epochs and score thresholds from 0.10 to 0.90 at intervals of 0.05. Prefer the higher threshold on a tie, then the earlier epoch.

Retain raw measured support independently from every estimated contour. Do not promote an inferred cell to an observation. A failed ground plane yields no predicted cells and counts against recall on positive scenes. The downstream planner must decline such an input even if the contour is empty.

## Endpoints

Primary contrast is total cell intersection over union of the context network minus the tuned geometric method, on test. Report precision, recall, forward distance at least 2 m, boundary recall (any of eight adjacent cells negative, including off-grid), and recall where the fused geometric grid has fewer than two distinct rays. Count missed connected components using eight-neighbor connectivity. A miss has no overlap at all. Count completely missed positive scenes, flat-scene false alarms and any false alarm on scenes with no positive label. Include absolute height error on positive cells, and all cells with unmeasured estimates set to zero. For applicable learned estimates include their explicit predictions even when they extrapolate into unseen space.

Pair differences by scene with 4,000 resamples of whole scenes, seed 459613. Keep fitting and all thresholds fixed. Report each stress condition separately. Never select a route or certify a command from a positive map result alone. A separate closed-loop study is needed for mechanism contact, tracking and hold behavior.
