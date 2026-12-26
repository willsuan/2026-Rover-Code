# Completing a missing right-camera image

The [original view predictor](../README.md) projects the preceding measured map into the current cameras. On the recorded cart it leaves 13–20% of the right image without a usable current-left projection. Carrying the old right pixel there is inexpensive, but a moving camera often sees new terrain at that pixel. This follow-up predicts intensity in that region while keeping **the same measured geometry and the same support mask**.

Read the [comparison plan](PROTOCOL.md) and [measurements](RESULTS.md). The trained output is for offline visual comparison. It does not establish that a surface is present, visible, traversable or at a particular range.

## Where the additional pixels come from

1. The [frozen predictor](../cpu/predict.py) gets a measured stereo history and a new left image. The right exposure being predicted stays outside both filters.
2. The [candidate builder](bank.py) enumerates only the missing sites. A *border* site has a projected disparity but its corresponding left sample would fall off the right edge. A *hole* has no projected disparity at all.
3. At a hole, OpenCV's labeled distance transform retrieves a nearby supported disparity. A 13 × 13 local minimum and maximum give background and foreground alternatives. These hypotheses exist only long enough to look up colors. No write goes to the measured or projected depth field.
4. The twelve possible samples include the last right pixel, a rotation-only warp, earlier stereo appearances, a translated current-left sample, foreground and background alternatives, a clamped boundary, a direct copy and a blurred sample. Each has an availability mask. A global learned mixture provides the stronger fixed control.
5. The [adaptive network](mixture.py) uses 44 inputs, including relative intensities, mask bits, image and disparity cues, and motion-fit statistics. Two 32-unit ReLU layers produce twelve mixture logits, a brightness correction bounded by ±12 levels and a positive estimated error scale. The masked softmax gives invalid candidates zero weight. The error scale concerns brightness alone.
6. The [replay](compare.py) reveals the current right exposure after every arm finishes. Only the newly measured pair updates the map. At a tracking refusal every arm carries the previous right image and restarts from the next measured pair. Capture gaps longer than three seconds start a new history.

The adaptive network has 2,958 learned coefficients and 88 normalization values. The global control learns just 14 scalars on the same training sites with the same optimizer schedule length. Both run for 18 epochs. The objective combines smooth absolute image error with a Laplace scale loss whose target residual is detached. The selected epoch minimizes unrounded absolute error on the selection section.

## Reproduce

Follow the [recorded experiment](../README.md#recorded-research-comparison), keeping `d`, `r`, the single-thread limits, `model.json` and the two original measurement folders. Also provide the pinned section 08 archive alongside the other four. Follow the source's usage conditions. Keep all recordings, derived images and fitted coefficient files local.

The measured comparison uses the [native base predictor on macOS](../cpu/README.md#reproduce). Build its module and put it on `PYTHONPATH` first. Omit `--accelerate` on all three comparisons to use the Python reference base instead. The completion step itself uses OpenCV and NumPy.

```bash
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/completion
python -m stereo_mapping.completion.fit "$d" "$r/model.json" "$r/completion"
for s in 8 20 12
do
  python -m stereo_mapping.completion.compare "$d" "$r" "$s" --accelerate
done
```

Start in a fresh experiment directory. The comparison writes numerical records to `section8.json`, `section20.json` and `section12.json` and separate latency records to matching `-time.json` files. The second and third runs require the first comparison to be present with the same model, implementation and sources. They also check the original capture order, decisions, inliers, support fraction and full-frame base score. The last run seals the predeclared criteria in `decision.json`.

## Using one output

[The forecast function](engine.py) returns a `Display` object. Use `display.image` for a predicted view. Mark `display.indices` as **estimated with no usable projection**. These are flat raster indices into the image. `display.scale` is in the same sparse order. The original transport mask remains `display.base.scale > 0`. Even its supported pixels are predicted intensities. No current-right observations are available at that point.

```python
from stereo_mapping import filter, memory
from stereo_mapping.completion import engine, fit
from stereo_mapping.cpu.predict import Reference

base, parent = filter.load(study / "model.json")
models, key = fit.load(study / "completion", parent)
predictor = Reference(base["temporal"])
history = memory.update(first_measured_pair, None)
display = engine.forecast(predictor, models, history, current_left)
# Obtain the actual right exposure and score the view before updating.
history = memory.update(current_measured_pair, display.base.step)
```

The example assumes consecutive measurements and successful tracking. Use [replay](compare.py) for the refusal and gap handling. If there is no new measured stereo pair, do not put the completed image in either camera slot. The [multi-frame outage check](../OUTAGE.md) tests a different protocol.

## Inspect losses without reading any imagery

The small [numeric probe](probe.py) takes the saved score files and model hashes. It checks the recorded block schedule and summaries, then lists the worst losses against one control. An individual index can also identify a tracking refusal.

```bash
python -m stereo_mapping.completion.probe "$r" --count 3
python -m stereo_mapping.completion.probe "$r" --index 20540
python -m stereo_mapping.completion.probe "$r" --opponent previous --index 21292
python -m stereo_mapping.completion.probe "$r" --index 20773
```

At 20540 the old right pixel was already accurate. At 21292 a simple geometry-based warp was better. At 20773 none of the learned filters ran. The `improvement` field is opponent MAE minus adaptive MAE. A negative value means the alternative was better. A low observed carry error is diagnostic only. Using it to choose a fallback at prediction time would require the withheld answer.
