# Surface evidence for pickup and placement

[Results](RESULTS.md) · [Other observed sites](SITES.md) · [Design and comparisons](PROTOCOL.md) · [Wider search](../grip_search/README.md) · [Earlier height check](../low_obstacles/README.md)

A narrow, shallow ridge can interfere with the fingers. It can also strike the carried tool near release even when the pickup is clear. This study keeps the original proposed grasp and compares changes to **where to put the tool down**. It also measures the effect of one more veto at the fingers. The scope is offline inspection and simulation. No path is connected to actuators.

## Observation

[Measurement](measure.py) projects each calibrated camera ray onto the table. The reference pixels outside the work strip provide a robust height offset and dispersion per exposure. At a work pixel, supporting ranges contribute with inverse variance weights. Excess variation attenuates the height score. Each camera pixel contributes at most one spatial observation. Missing depth cannot supply color support. The model uses the same 176 × 128 mm region in both views.

| Channel | Data for each camera on 4 mm cells |
| --- | --- |
| 0 | Count of distinct measured rays |
| 1–2 | Half the average and positive peak of the bounded height statistic |
| 3 | Mean height in centimetres, clipped per return |
| 4–5 | Mean supported fraction and inverse scatter inflation |
| 6–7 | Local brightness and chromatic contrast, or zeros for the range ablation |

The [statistical detector](measure.py) checks 12 and 20 mm neighborhoods. Calibration and extra exclusions use cells centered at least 21 mm from the registered shaft centerline, matching the earlier measured finger region. The two [network variants](model.py) have identical capacity. The [single-window reader](screen.py) uses only NumPy and OpenCV for prediction. It checks all calibration identities. The [landing comparison](landing.py) retains the original observed obstacles and only adds exclusions. The `region` control uses a dense sampling of the entire measured rectangle. A cell or sample is a point in the existing enlarged footprint check. This is a discrete approximation, not a continuous swept-volume guarantee. The extra detectors cover neither an unknown receiving table nor the entire arm path.

## Reproduce

Start with the [grasp models and calibrated low-obstacle weights](../low_obstacles/README.md) and its environment. Keep the same `PYTHONPATH` and single-thread numerical settings. The variables `out`, `m` and `t` point to the folder containing the two ONNX bundles, the prior weights and the full earlier calibration, respectively. Use a new run folder for each independent training environment.

```sh
r=run
d="$r/near-surface"
w="$r/surface-readers"
cut="$r/surface-threshold.json"
python -m near_surface.archive "$d" fit0 fit1 fit2 fit3 dev cal test small pattern
python -m near_surface.train "$d" "$w" range color
python -m near_surface.evaluate "$d" "$w" "$m" "$t" "$cut"
python -m near_surface.evaluate "$d" "$w" "$m" "$t" "$cut" --score "$r/surface-results.json"
b="$r/surface-transfer"
python -m near_surface.transfer "$out/head-net" "$out/surface-net" "$m" "$t" "$w" "$cut" "$b" small0 small1 stress solid negative
python -m near_surface.results "$out/head-net" "$out/surface-net" "$m" "$t" "$w" "$cut" "$b" "$r/surface-transfer.json"
python -m pytest -q experiments/near_surface
```

Use `--verify` to reconstruct the corresponding artifact, including training or physical simulation. A small development pass uses `--pilot` throughout all six study commands in a separate run directory. The full earlier calibration remains required. The trainer supports a separate CUDA fit with `--device cuda`. A deployment decision would require a fresh equivalence check on the target device.

[Inspection scoring](evaluate.py) verifies the matched depth and labels before comparing the color-only perturbation. [Transfer scoring](results.py) works on whole scenes. [Replay](transfer.py) counts a repeated action once even if the number of supporting cells changed. Observed poses, turn and offset must agree. Mechanical verification requires the simulated release and a separately evaluated delivery witness.

## Review a saved capture

With `capture` pointing to [the paired nine-frame format](../grasp_revisit/README.md#compare-one-stored-observation), use the full model bundles.

```sh
python -m near_surface.landing "$out/head-net" "$out/surface-net" "$m" "$t" "$w" "$cut" "$capture" "$r/landing-check.json"
```

Read `parent` for the prior height outcome, `status` for the availability of new evidence, then `cells` for the count of flagged locations and `veto` for the finger overlap decision. Within `decisions`, `landing_changed` indicates a change of measured offset or wrist turn relative to the earlier wider search. Withholding a motion counts as no change of landing and no proposal. This file contains no executable pose. The full recording is validated up front. An earlier decision receives only its own prefix and cannot borrow a later exposure.
