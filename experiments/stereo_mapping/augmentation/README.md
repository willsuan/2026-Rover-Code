# An equal-budget test of visual domain randomization

The [protocol](PROTOCOL.md) pairs clean repeats, global image changes and spatially coherent simulation at the same locations and instants. All models see a sequence of prior stereo pairs and the new left image. Each one predicts a missing right exposure and separately estimates the reliability of the projected geometry.

The [held results](RESULTS.md) include the simulated improvement, the failed geometry criterion and the negative transfer result on a recorded cart.

## Reproduce

Use the [offline environment](../README.md) and a new local directory outside the checkout. The simulation and fits need no external assets, network, GPU or rover. Run from the repository root. Expect substantially more work than one short demonstration.

```bash
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
a="$(mktemp -d)"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/augmentation
python -m stereo_mapping.augmentation.preview "$a/inputs"
python -m stereo_mapping.augmentation.fit "$a"
python -m stereo_mapping.augmentation.compare "$a"
python -m stereo_mapping.augmentation.preview "$a/preview" --model "$a"
```

The optional separate camera check uses local research data. Set `d` as in the [recorded comparison](../README.md), with the original image archive for section 08 and the traverse logs. Follow the recording's use conditions. Keep all extracts, estimates and per-frame records local.

```bash
python -m stereo_mapping.augmentation.compare "$a" --cart "$d"
```

The fitting command seals the three pairs of numerical networks in `model.json`. It includes source identities, site and interval records, hashes of unique matched pixel identities, sample counts and complete validation histories. It does not retain a training image cache. Each test site gets a separate score file and a timing file tied to the score's digest. The decision file identifies all six site measurements. Timings vary by machine and load. Use a fresh directory for a new run.

## What changes in the camera

[The generator](scenes.py) renders each eye independently at 512 × 384. Surface disparity and the prescribed optical pose locate a point in world coordinates. A mineral pattern stays fixed on the surface. A second field moves at 0.7–1.9 m/s and modulates light after a slanted projection onto the ground. Dust mixes warm airlight with the scene, using transmission `exp(-density × slant range)`. Treat sky as 47 m for this effect. These are approximate effects applied to rendered color values before the grayscale readout. There is no radiometric calibration or scattering solver.

| Quantity | Training and selection | Perturbed test |
| --- | ---: | ---: |
| Shadow strength | 0.33–0.57 | 0.64–0.79 |
| Added extinction per metre | 0.025–0.055 | 0.069–0.101 |
| Blur sigma in pixels | 0.60–0.91 | 0.95–1.21 |
| Added noise sigma in gray levels | 1.8–3.6 | 4.2–5.5 |
| Smear scale as fraction of sensor width × height | 0.08 × 0.12 | 0.13 × 0.19 |
| Failed columns on left | 2 | 5 |
| Full left shutter loss | None | Frame 8 |

Only the relevant interventions apply in each condition. A condition with sensor faults blurs and adds noise in both eyes. A fixed smear, bad columns and the blackout concern the left only. The global arm uses the mean gain or mean transmission from its own exposure's simulated field. The spatial arm retains the full field. The two arms have identical sensor corruption in the sensor-only case. The comparison therefore tests whether **spatial structure** adds value beyond global changes and the same sensor intervention. Both augmented arms use physical simulator information during data generation.

## What stays hidden

Only [the inference interface](inference.py) produces estimates. It receives the old measured history, the current left image, fixed coefficients and an ordinal used to rotate model timing order. All arms use the same pose and support. The current right and reference disparity enter the [scoring function](compare.py) only after prediction. Each estimator sees actual measured stereo at the next step. A camera refusal resets the recurrent depth with the new measured pair. This retains the consequences of a black left shutter on the following interval.

Whole-frame MAE includes the previous right at unsupported pixels and through refusals. The bilinear baseline uses the same projected support and fallback. Coverage includes refusals as zero. Scores conditional on supported rays average per-frame means among usable frames. The 0.95 geometry threshold coverage includes all pixels on all requested intervals. Failure at that threshold pools accepted rays within each site and condition. The label applies to the **uncorrected** disparity. The separate corrected disparity error only compares projected rays where the renderer hits a finite surface.

[The confidence follow-up](confidence/README.md) keeps this comparison fixed. It uses new sites to test corrections from measured depth agreement and image quality under combined faults.

## Shareable demonstration

The first 24 instants of development seed 2027 use one camera track across five environments. This path matches [the earlier procedural clip](../SCENE.md). The new export has no point cloud. Both shutter-loss conditions have a black left image at zero-based frame 8. The right camera stays visible for later scoring.

`scene.json` records calibration, times in seconds, poses relative to the first left camera and two renderer disparity PNGs per instant. Read each uint16 disparity as pixels divided by 256. Each frame has a `conditions` dictionary keyed by `clean`, `lighting`, `haze`, `sensor` and `compound`. The `rgb` file shows the left scene and any disturbance before the final grayscale response. The `left` and `right` PNGs are the actual simulated camera inputs. Only `left` is visible during prediction.

With the fitted model, each condition also has a status. The first pair has status `start`. A lost step has a reason in `stats` and a `fallback` image. On successful steps inspect the following relative files.

| Field | Meaning |
| --- | --- |
| `baseline` | Bilinear sampling of the new left image at projected correspondences |
| `support` | White where the model predicts, black where it carries a pixel |
| `projected_disparity` | uint16 divided by 256, zero outside support |
| `failure` | White where the projected geometry fails the label, restricted to support |
| `models[arm].pred` | The corresponding prediction rounded to display gray levels |
| `models[arm].geometry_confidence` | Reliability score multiplied by 255, rounded to uint8 |
| `models[arm].accepted` | White where the original floating-point score reached 0.95 |

The arm names are `repeat`, `global` and `spatial`. The saved statistics use unrounded forecasts. Keep renderer truth, model estimates and the later revealed camera image visually distinct. This illustrative clip is separate from all numerical test sites.
