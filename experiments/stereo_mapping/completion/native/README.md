# Faster missing-region inference

The [original appearance comparison](../README.md) keeps the NumPy implementation as its numerical reference. This optional C++17 module fuses normalization, availability masking and the short weighted reductions over twelve candidate colors. It keeps the original NumPy matrix products, exponential, hyperbolic tangent and final error scale. Each ray uses float32 arithmetic in the same order. No model changes or retraining are needed.

## Build and verify

For the recorded comparison use the same serial environment, `d`, `r`, [native base predictor](../../cpu/README.md) and measured section 08 outputs as the [completion experiment](../README.md). The tests use only local procedural fixtures. The paired benchmark uses the earlier section 08 comparison with the Accelerate base on macOS and checks its module digest.

```bash
cmake -S experiments/stereo_mapping/completion/native -B "$r/completion/build" \
  -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$r/completion/build" --parallel 1
export PYTHONPATH="$r/completion/build:$r/cpu:$PYTHONPATH"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/completion/native
python -m stereo_mapping.completion.native.benchmark "$d" "$r" "$r/completion/speed"
```

The [predeclared checks](PROTOCOL.md) require identical image and error-scale arrays on each accepted interval. They recheck refusals, support, track inliers and numerical errors against the earlier run. The benchmark writes `parity.json` and a separate `timings.json`. Only enable the module in a matching environment after testing it. A different reduction order in the numerical environment can change equality.

For a single offline view with the [same forecast API](../README.md#using-one-output), replace the adaptive predictor only. The rest of the dictionary remains intact so the diagnostic controls can still run.

```python
from stereo_mapping.completion.native import Native

accelerated = {**models, "adaptive": Native(models["adaptive"])}
display = engine.forecast(predictor, accelerated, history, current_left)
```

## Paired measurement

The check passed on the same loaded arm64 Mac with Apple Clang 21, Release build, Python 3.11.15, OpenCV 4.11 and NumPy 1.26.4. Every one of the 1,155 accepted intervals reproduced the full float32 image and every brightness-error scale, including **34,376,173** missing-region values across **227,082,240** image pixels. The same six refusals remained refusals.

The native filter met both registered speed conditions. Median CPU fell **32.1% for the filter and display write**, **17.6% for all added completion work** and **4.7% for the whole predictor**. The latter includes the shared original camera predictor. This second timing trial pairs implementations on the same frames. Host load differed from the initial [recorded comparison](../RESULTS.md).

| Included work | NumPy CPU | Native CPU | NumPy wall | Native wall |
| --- | ---: | ---: | ---: | ---: |
| Adaptive mixture and display write | 13.35 / 20.50 | 9.06 / 14.14 | 19.13 / 36.78 | 13.10 / 26.74 |
| Above plus candidate construction | 23.02 / 33.93 | 18.96 / 27.72 | 33.97 / 57.53 | 27.90 / 50.53 |
| Above plus base prediction | 89.84 / 112.03 | 85.66 / 107.28 | 131.68 / 203.34 | 125.11 / 195.46 |

Cells show median / 95th percentile milliseconds. Each pair shares a single base prediction and candidate matrix. Both paths write their own full image and produce a sparse scale vector. Execution order alternates ABBA across accepted intervals. The native implementation used less CPU on 1,034 intervals and less wall time on 919. The median paired savings were 4.11 ms CPU and 5.90 ms wall. Neither timing includes subsequent measured stereo, scoring or diagnostic controls. The optional fast path is suitable for this tested offline display environment.
