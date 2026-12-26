# Where a projected surface stops being trustworthy

A [disk score](../README.md) assigns one number to each oriented point in a completed cloud. It cannot tell that one ray hits the centre while another grazes the disk edge beside an occluding rock. This experiment estimates trust **after** projecting the measured cloud into a particular camera. Scores vary from pixel to pixel on the same disk. The underlying geometry never changes.

The [registered comparison](PROTOCOL.md) has two parts. A synthetic study can measure wrong depth directly in the original procedural renderer. A separate retrospective test on the Devon Island hand-pushed cart can check agreement only where the actual cameras have distinctive reciprocal patches.

## Reproduce

First complete the [original surface experiment](../README.md#reproduce), including its optional `demo` export, in the same serial CPU environment with `s` set to the surface study directory. The same C++ extension is used for projection. No additional compiler target or downloaded model is needed. Here `scene` is the original 84-pair procedural map directory used to make `$s/demo`.

```bash
export PYTHONPATH="$s/build:$PYTHONPATH"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/surfaces/views
python -m stereo_mapping.surfaces.views.fit "$s"
python -m stereo_mapping.surfaces.views.compare "$s"
python -m stereo_mapping.surfaces.views.illustrate "$s" "$scene" "$s/views/demo"
```

For the optional recorded check only, set `d` as in the [recorded comparison](../../README.md#recorded-research-comparison). This run requires the section 08 archive and pinned camera logs. It checks the full simulated comparison and then uses the selected simulation models without refitting. Keep the research data and outputs local.

```bash
python -m stereo_mapping.surfaces.views.cart "$d" "$s"
```

## Measuring geometry at the query

[Projection](projection.py) first renders the nearest disk hit. At any pixel the plane's ideal disparity is affine in image coordinates. Let `n` be the normal in the requested camera, `p` the disk centre and `B` the stereo baseline. Its local disparity gradient is `B × (n_x, n_y) / dot(n, p)`. Compare the expected plane to actual nearest hits one and four pixels away along each image axis. Treat larger disparities as closer surfaces and smaller values as farther. Exclude absent neighbors and rays whose extrapolated plane is behind the camera.

The new 19 inputs combine these signed depth disagreements with projected radius, distance from the disk centre in radii, current incidence, loss of incidence relative to the strongest supporting camera, depth, support in two neighborhoods, local score and median depth, and measurements from the earlier reconstruction. The fixed penalty control reduces the earlier score for grazing rays, outer-disk hits, missing neighbors and depth jumps.

Both learned candidates have exactly 19 inputs. The second camera-independent control refits [the original disk features](../__init__.py) using the exact same sampled pixels and answer labels as the new model. Both try the original logistic and two-layer architectures. Only the new view estimate uses the frozen earlier model's score as an input. This comparison controls supervision and the size of the fitted network. Computing the earlier scores adds work.

At 70% retention each model keeps the same number of nearest-hit pixels over the image. Masks are fixed before revealing any reference. A rejected foreground pixel remains empty. At threshold 0.95 all accepted hits are counted without filling the quota. No threshold certifies a physical range.

## Real images and later observations

[Recorded transfer](cart.py) reconstructs a fresh local cloud using 16 actual stereo pairs per clip. It estimates the next pose from the latest measured depth and the two left-camera frames. The new left frame determines motion only. The right frame is excluded from cloud construction, camera pose, features, inference and masks. This path uses no reference positions or synthetic camera turns.

After prediction, [an independent sparse matcher](../../patches/README.md) looks for distinctive reciprocal patches in the actual target stereo pair. Report how many match sites survive the earlier full-image mask and how many of those disagree. A second diagnostic ranks exactly 70% of the **checked** sites within each query. This isolates ranking at equal counts. It cannot decide online acceptance because the checked subset needs the withheld image.

## Matched overlays

The illustration command recomputes the original cloud and verifies its exact bytes, original disk probability vector, support, failure, unseen and original acceptance masks. It writes additional files in a separate directory. Use `views.json` together with the [original display files](../README.md#display-files) and verify `surfaces_sha256`. Associate rows by `queries[].index`.

The new `score` PNG encodes a per-pixel score times 255 rounded to uint8. White pixels in `view70`, `retrained70` and `penalty70` are the three additional masks at equal retention. `view95` uses the unrounded predicted score. Keep the originally exported `learned70` and `learned95` for comparison. These additional views are retrospective overlays, separate from both simulated test sites and recorded transfer.

See [results and counterexamples](RESULTS.md).

## Audit the sparse reference

A separate [matched simulation](REFERENCE.md) checks what happens when a 16-pair surface map is scored only at reciprocal patch locations. It uses five new rendered sites and the same image-based motion estimator and map builder as the recorded transfer. It requires the completed synthetic view study, without any real camera files.

```bash
python -m stereo_mapping.surfaces.views.reference "$s"
```

Inspect `$s/views/reference.json`. The `full` group uses all known renderer surfaces and sky. For each of `main` and `strict`, `uniform` evaluates renderer truth on an equal-sized random sample, `truth` evaluates renderer truth at reciprocal patch sites and `proxy` evaluates the patch disparity at those same sites. The `fixed` comparison keeps the masks chosen over the full image before scoring. The `matched` comparison ranks the selected subset again.
