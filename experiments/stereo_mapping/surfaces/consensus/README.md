# Recovering close surfaces from individual observations

The [view-dependent check](../views/README.md) can suppress a convincing but misplaced rock. In development view 35, it also rejects almost every close pixel. This [separate trial](PROTOCOL.md) asks how much geometry can be recovered **without dropping a single existing hit**. The [results](RESULTS.md) compare the original map, direct geometric rules and fitted alternatives on hard side views. It is a retrospective display experiment on original simulated terrain.

The [line-of-sight follow-up](../visibility/README.md) fixes the robust estimate and checks whether earlier cameras support free space in front of it. A separate bounded depth adjustment tests a different use of those observations.

## Run the comparison

Use the [surface study environment](../README.md#reproduce) and the same `_surface_checks` build. No prior model, cart footage, GPU or network access is needed for these steps. Keep the same interpreter, extension and serial settings through training and evaluation. Run from the repository root with a fresh output directory outside the checkout.

```bash
export PYTHONPATH="$s/build:$PYTHONPATH"
c="$s/consensus"
mkdir "$c"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/surfaces/consensus
python -m stereo_mapping.surfaces.consensus.fit "$c"
python -m stereo_mapping.surfaces.consensus.compare "$c"
```

Training saves the sampled site and camera identities, per-epoch losses, selected numerical weights and code identities to `model.json`. Comparison checks the training source, labels every site separately and writes `decision.json` with the hashes of those records. Each separate timing file identifies its measurements.

## How a surface is selected

1. The [map builder](observations.py) keeps the original 4 cm voxel map and the observations that went into it. The latter are oriented points from reciprocal stereo with estimated motion and temporally filtered depth. Several frames can share depth evidence. They are not independent measurements.
2. The [ray test](rays.py) projects the coarse disks. Only a hit at estimated axial depth up to 3 m can change. Render each frame's points separately with radius 1.8 times the source pixel footprint. At each candidate hit, take the nearest intersecting disk from each frame. Keep the old estimate unless at least three frames contribute.
3. The weight of a source intersection uses its original stereo confidence, projected angle and change in resolution. With disparity `d` at the inspection ray and `s` at the source centre, approximate the projected disparity error by `0.18 × (d / s)²` px. Divide confidence by this squared error plus a floor of `0.45²`. Multiply by `min(1, 2 × incidence)²`, where incidence is the nonnegative cosine toward the camera. This is a heuristic weighting, without a calibrated variance guarantee.
4. Compare the nearest hit, lower median, strongest weight and weighted median. The guarded version excludes disparities below 65% of the original. Its robust variant reweights about that guarded median with a Cauchy kernel of width `0.5 + 0.015 × median` px. A separate front rule seeks the closest cluster spanning at most 1.2 px or 2.6%, whichever is larger. It needs three observations and at least one tenth of all hits. It then takes a weighted median of disparities at least 75% of that cluster's centre. If unsupported, retain the original.
5. The [learned version](model.py) combines all 12 candidates by softmax with up to 2 px of additional adjustment. Compare a single global mixture to a two-layer network with 48 units per layer. The network also sees 14 cues about agreement, support, weight and depth edges. Both minimize a combination of smooth absolute and log squared errors and select the epoch with the lowest validation MAE. The estimator sees no query reference pixels.

Coverage is fixed across methods. Some rays go straight through missing foreground to real but irrelevant background. Their errors count even when that background never qualified for refinement. Errors are measured on references within 2 m, beyond 2 m, and all finite surfaces. Sky hits are counted separately. A failure exceeds 1 px disparity or 10% reference-relative axial error. Axial estimates use the renderer's calibrated focal length and stereo baseline.

## Inspect the six development views

First make the [original surface examples](../README.md#reproduce). Set `scene` to the 84-pair procedural map directory from that step. The exporter checks that the map bytes, support masks, disparity, reference disparity and original failures still match. Output goes to a new directory.

```bash
python -m stereo_mapping.surfaces.consensus.illustrate "$c" "$scene" "$s/demo" "$c/demo"
```

Join `consensus.json` to `surfaces.json` using `surfaces_sha256` and each query's `index`. These six original views include a development case used to design the rules. They never enter the held comparison.

- `eligible` is a binary map of pixels with at least three intersections and original estimated axial depth within 3 m. `votes` gives raw frame counts only at the original close candidates.
- Each `*_disparity` is a 16-bit PNG scaled by 256 and clipped to 65535. Each `*_failure` uses the full-precision prediction and includes hits on sky. Use the original `support` throughout.
- `source_rgb` shows the source sample closest to the **learned** disparity at eligible locations, and the original rendering elsewhere. No target image enters this selection. This display color conveys neither a predicted appearance score nor a confidence bound.

Try `035-robust_failure.png` and `035-learned_failure.png` next to the original `035-failure.png`. Use view 43 for a second comparison. The earlier score overlays apply to the original map alone.
