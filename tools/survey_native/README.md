# Accelerated depth survey

[Controlled comparison](PROTOCOL.md) · [Generate models and observations](../../experiments/single_survey/README.md)

The [C++17 code](survey.hpp) shares the robust plane estimator with [the original stereo projector](../stereo_preview/projection.hpp). It builds the height statistics and support map from the same cell membership. It can skip the two ray samples for geometry and the measured-only network. Intrinsics and the sampling pattern are fixed to the synthetic rig.

Build against the same Python used for [the single-image study](../../experiments/single_survey/README.md). Install pybind11 2.13.6 and CMake. Only exporting new graphs and running graph-conversion tests require ONNX 1.17.0 and protobuf 5.29.5. The OpenCV 4.11.0.86 CPU reader requires neither PyTorch nor ONNX. Set `r` to the same external output directory. The command below prepends the extension to the existing experiment paths.

```sh
B="$r/survey-cpu"
cmake -S tools/survey_native -B "$B" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$B"
ctest --test-dir "$B" --output-on-failure
export PYTHONPATH="$B:$PYTHONPATH"
python -m single_survey.export "$r/survey-models" "$r/survey-graphs"
python -m single_survey.parity "$r/survey-hold" "$r/survey-models" "$r/survey-graphs" \
  "$r/survey-results" "$r/survey-parity.json"
python -m single_survey.timing "$r/hazards" "$r/survey-hold" "$r/survey-models" \
  "$r/survey-graphs" "$r/survey-time.json"
python -m pytest -q experiments/single_survey
```

Append `--verify` to regenerate the export and parity files. The timing verifier checks the previously measured durations, pairing, images and summaries. Use a second output path to actually repeat the timing. For the standalone native test without Python set `-DSURVEY_PYTHON=OFF`. On supported compilers, a Debug build with `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"` also exercises numerical and memory checks.

The graph starts at a 1 × 16 × 48 × 52 float tensor after half-precision rounding and any channel ablation. The output is the raw 1 × 2 × 48 × 52 tensor. Use [the reader](../../experiments/single_survey/runtime.py) for the measured support, missing observation logic, clipping and decision threshold. Use one graph instance per worker. Only load known experiment bundles. These artifacts are for offline review and expose no vehicle command path.

## Check the decision boundary

[Measured latency and numerical comparison](RESULTS.md) · [Reference and fallback](../../experiments/single_survey/recheck.py)

A graph output barely crossing its threshold can change a cell. Use `single_survey.recheck.predict(methods, "rays", image)` with a loaded `single_survey.runtime.Methods` instance to return the contour, measured support, reason and a flag indicating an expensive second pass. The original graph path remains available for diagnosis.

```sh
python -m hazard_map.corpus "$r/survey-guard" test oblique corrupted --seed 773647
python -m single_survey.recheck "$r/survey-hold" "$r/survey-models" "$r/survey-graphs" \
  "$r/survey-recheck-original.json" --original
python -m single_survey.recheck "$r/survey-guard" "$r/survey-models" "$r/survey-graphs" \
  "$r/survey-recheck-fresh.json"
for pass in 1 2
do
  python -m single_survey.recheck "$r/survey-guard" "$r/survey-models" "$r/survey-graphs" \
    "$r/recheck-time-$pass.json" --warm "$r/hazards"
  python -m single_survey.slow_path "$r/survey-guard" "$r/survey-models" "$r/survey-graphs" \
    "$r/survey-recheck-fresh.json" "$r/recheck-events-$pass.json"
done
```

For verification append `--verify` to each command in order. Numerical verification replays every scene. Timing verification recomputes the summaries, while the second timing run is needed to measure again. The conditional cost program uses the exact list of activations from the fresh-set review, so verify that file first.
