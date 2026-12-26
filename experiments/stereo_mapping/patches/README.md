# Check predicted depth where a stereo patch is distinctive

A plausible image can hide a range error. The [first recorded diagnostic](../RESULTS.md#image-uncertainty-and-geometric-disagreement) compared old and new semi-global stereo estimates, which can share errors. Here the later-revealed stereo pair supplies a separate correlation measurement at sparse, distinctive corners. This tests **agreement between methods on the same cameras**. It cannot establish true range or error rates on ambiguous rock, smooth sky, occlusion boundaries or other unscored pixels.

## Reproduce

Use the single-thread [offline setup](../README.md), the original procedural model and `quarry-learned` export, and the [recorded camera comparison and section 08 completion replay](../completion/README.md). Use the same Python environment and native base module. The numeric completion filter and its optional accelerator are unnecessary at inference here. Section 08 was already studied. These are retrospective comparisons.

```bash
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/patches
python -m stereo_mapping.patches.oracle "$r/quarry-learned" "$r/patches/oracle.json"
python -m stereo_mapping.patches.fit "$d" "$r" --accelerate
python -m stereo_mapping.patches.compare "$d" "$r" --accelerate
```

Omit `--accelerate` for both commands if the earlier comparison used the numerical Python base. Use the same program versions across stages. The oracle and small tests require no external recording. The recorded runs read only the locally pinned section 21, 22 and 08 archives plus local training and score files. Keep data and fitted coefficients local. The fitting command seals the model, original sources, sample identities and selected training history. The comparison seals a per-frame score file and its separate timing record.

## What the corner comparison means

1. [Predict the whole common region](inference.py) before choosing any target corner. Use the new left image, the preceding frozen stereo map and prior stereo frames. Both one-pair and fused projections must have positive disparity and a valid corresponding left sample. The base and completed camera experiments have exactly the same geometry here.
2. [Read the actual right image](match.py). Choose right-hand corners with no reference to estimated depth. Search for each 11 × 11 patch along the corresponding left row, checking the peak against nonadjacent alternatives. Repeat in reverse and compare the two subpixel disparities. Restrict the diagnostic to mutual matches. The stricter subset raises correlation and uniqueness requirements and halves the tolerated reciprocal error.
3. Compare every precomputed forecast at the same checked pixels. Zero supervision weight goes to other locations. The [synthetic diagnostic](oracle.py) independently checks the matcher itself on the original 84-frame demonstration. Its right reference disparities are renderer values rounded to 1/256 px.
4. Fit a median bias, a robust [affine residual](model.py) and the [existing 24-input geometry network](../quality.py) using recorded reciprocal matches as proxy targets. The network is trained from scratch with a classification output for the **uncorrected** fused prediction and a separate bounded disparity correction. The frozen network trained only on other simulated terrain is a transfer control.
5. For each comparison use the [registered metrics](PROTOCOL.md). An axial error uses `abs(d_patch / d_prediction - 1)`. At a fixed retention the learned ranking, local texture, projected map weight and predicted brightness-error scale choose equal counts of checked pixels. All these rankings concern uncorrected geometry.

The quality model sees only descriptors from the temporal camera predictor. At scoring time neither the chosen corner positions, nor the existence of reciprocal matches, nor the current right image can change any predicted value. The fact that a point later admits a strong match limits what can be inferred from these scores. Never use this reference to decide which online predictions to trust.

Read the [measured comparison](RESULTS.md) for the limits of the observed gains and individual counterexamples.
