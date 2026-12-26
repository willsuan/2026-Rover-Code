# Reconstruct the terrain and predict a missing camera

[Recorded comparison](RESULTS.md) · [Missing regions](completion/README.md) · [Patch agreement](patches/README.md) · [Image protocol](PROTOCOL.md) · [Frozen decisions](SELECTION.md) · [Procedural fixture](PROCEDURAL.md) · [Visual augmentation](augmentation/README.md) · [Surface checks](surfaces/README.md) · [Close surfaces](surfaces/consensus/README.md) · [CPU checks](cpu/README.md) · [Five-frame outages](OUTAGE.md) · [Scene format](SCENE.md)

Given the current left camera and the preceding stereo pairs, predict the current **right** exposure. Project an image-space map of inverse depth to both new focal planes, resolve competing depth layers and sample the left view at each visible right ray. A small learned filter compares nearby hypotheses with **both older cameras** before mixing the available appearances. The current right image stays outside prediction and supplies the test answer. A separate voxel cloud reconstructs the measured terrain for offline inspection.

The image estimate targets a missing exposure. It cannot replace a depth observation. A useful brightness estimate can be geometrically wrong, especially at depth boundaries, on weak texture or when the cart barely moves. The local display merges a completed sequence and therefore includes later measurements. Never treat an animated reveal of the display as evidence of online visibility.

## Try the original simulated valley

Run from the repository root in the [full offline environment](../../tools/offline/README.md). Use Python 3.11 and a fresh output directory outside the checkout. The first export needs no training, GPU, camera, external assets or recording. It produces 84 frames, independent stereo images, reference and estimated camera poses, reference disparities, a color cloud and predictions.

```bash
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping
python -m stereo_mapping.demo "$r/quarry-analytic" --quarry
```

For the learned version, fit from scratch on four different procedural sites, select epochs on two others, and score three more. The demonstration seed is separate. The training script renders its own inputs in memory. Keep the CPU environment consistent between the fit and replay.

```bash
python -m stereo_mapping.synthetic train "$r/procedural"
python -m stereo_mapping.synthetic score "$r/procedural"
python -m stereo_mapping.demo "$r/quarry-learned" --quarry --model "$r/procedural/model.json"
```

The procedural model includes a separate reliability score for projected geometry and a bounded disparity correction. The [renderer's depth reference](PROCEDURAL.md) supplies training labels. Neither the estimate nor the correction updates the map. The public fixture uses only generated inputs.

For two independent inspection tasks, [vary light, dust, surfaces and sensor quality](augmentation/README.md) along a fixed track, or [move the camera away from the completed reconstruction](surfaces/README.md). The latter has matched reference views and acceptance masks. Query 27 shows how abstaining can reduce false surfaces. Query 35 shows a close outcrop where the learned score still accepts substantial depth error.

## Recorded research comparison

Use the University of Toronto [Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). This is an earlier pushcart recording, independent of CU hardware. Follow the source's use conditions and keep archives, extracts, model coefficients and derived images local. No network request is made by these commands.

Set `d` to the directory containing `rover-traverse-logs.zip` and the original `grey-rectified-512x384-sNN.zip` archives for sections 21, 22, 20 and 12. The [known calibration and digests](../stereo_odometry/devon.py) and [additional digests](../stereo_odometry/window/held.py) are checked by the shared reader. Do not unzip over a repository or substitute other releases.

```bash
python -m stereo_mapping.collect "$d" "$r/points" fit
python -m stereo_mapping.collect "$d" "$r/points" dev
python -m stereo_mapping.train "$r/points" "$r/model.json"
for s in 20 12
do
  python -m stereo_mapping.evaluate "$d" "$r/model.json" "$s" "$r/held$s"
  python -m stereo_mapping.outage "$d" "$r/model.json" "$s" "$r/outage$s.json"
done
python -m stereo_mapping.demo "$r/devon-clip" --devon "$d" --model "$r/model.json"
```

The last command exports only the development demonstration by default. Keep it private. Score files separate numerical outputs from host timings. Repeating a fit in a new directory lets you compare the exact model identity on the same host. [Optional native verification](cpu/README.md) checks the serialized frame errors before a separate survey of the estimated camera path.

The [missing-region experiment](completion/README.md) needs the additional section 08 archive. It estimates brightness only in the part of the image where the base model carries the previous right pixel. It preserves every supported estimate and never increases geometric coverage. The [reciprocal patch check](patches/README.md) independently measures disparity disagreement at a small fraction of distinctive corners on the same recording.

## Where the evidence enters

| Code | Available during inference | Held outside inference |
| --- | --- | --- |
| [Memory](memory.py) and [geometry](geometry.py) | Last complete pair, measured and fused previous depths, current left | Current right and all reference poses |
| [Ray sweep](rays.py) and [numeric filter](filter.py) | Previous pair, current left, calibrated transport and fixed coefficients | Training targets and current right |
| [Quality model](quality.py) | Same ray descriptors, separately fitted procedural coefficients | Simulator depth at prediction time |
| [Image completion](completion/engine.py) | Previous pair, current left and temporary color lookups around missing projections | Current right, measured map updates and reference geometry |
| [Evaluation](evaluate.py) | Finished predictions | The recorded right image is revealed for scoring and only then admitted to the next map update |
| [Cloud](cloud.py) | Completed, measured stereo pairs and estimated transforms | No synthetic image from the predictor enters measured geometry |
| [Pose survey](position.py) | Already sealed transforms | Independent reference positions first enter the scoring pass |

For a single offline prediction without running every control, use `cpu.predict.Reference` with the temporal model. Start with `memory.update(first_pair, None)`, call `engine.predict(history, current_left)`, score the result, and only then call `memory.update(current_pair, result.step)`. Start a new history after a gap over 3 s or a `motion.Lost` refusal. If the right exposure remains unavailable, use the separate [outage experiment](outage.py). Do not insert the forecast into either observation slot.

**Source credit.** P. Furgale, P. Carle, J. Enright and T. D. Barfoot, [The Devon Island rover navigation dataset](https://doi.org/10.1177/0278364911433135), *International Journal of Robotics Research*, 2012.
