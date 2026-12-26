# Predicting the next two seconds of camera measurements

[Question and decision rule](PROTOCOL.md) · [Navigation experiment](../README.md) · [Inputs](views.py) · [Flow](field.py) · [Scores](distances.py)

The generator receives the **same history** for seven candidate drives. It never simulates the next physics state. A separate articulated simulation produces the reference camera measurements. Every measured pixel in this experiment is synthetic. Keep the generated sample, the deterministic mean and the simulator target distinctly labeled when displaying them. Never feed them to the optical safety checks.

## Try the CPU experiment

From the repository root in Bash with the [offline environment](../../../tools/offline/README.md), this small replay can run without trained video weights or a GPU. Use a fresh directory. The small corpus exercises file binding, training, stochastic sampling and evaluation. Its figures are unsuitable for method selection.

```bash
set -eu
source experiments/action_latents/cluster/runtime.sh
run="$(mktemp -d)"
reference="$PWD/experiments/action_latents/reference"
python -m action_latents.corpus "$run/source" fit dev --limit 32 --serial-reference
python -m action_latents.cache "$run/source" "$reference" "$run/observations" fit dev --numpy
for check in "" "--verify";do
    python -m action_latents.imagine.learn "$run" "$run/fit" --epochs 2 $check
done
key="$(python -c 'import sys,hashlib; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$run/fit/fit.json")"
for check in "" "--verify";do
    python -m action_latents.imagine.study "$run" "$run/fit" "$run/report" dev --pilot --model "$key" $check
done
echo "$run/report/dev"
```

The score command writes per-start measurements in `metrics.npz`, paired statistics in `summary.json`, a selection record and a fixed illustration in `preview.npz`. Load numeric files with `allow_pickle=False`. The first eight starts have `history`, `projected`, `predicted_mu`, `samples` and `measured`. Samples have axes draw, start, drive, time, image row, image column and RGB. Holdout evaluation rejects a pilot, an altered fit, an altered scoring implementation or absent navigation locks. The [batch helpers](../cluster/imagine.sh) stage individual parts in temporary storage and check a second run before saving an archive.

## Where the stochasticity enters

1. Estimate an inverse-depth plane from the current noisy disparity using four rounds of robust reweighting. Back-project proposed floor rays along an already predicted path, handling exposure support explicitly. Treat pixels outside the prior frustum as unobserved. Fill those predictions with observed row color. A missing correspondence remains flagged. The model assumes no change in camera pitch or roll during that projection.
2. Encode history and motion proposals without supplying slot indices. Mix features around each 3 × 3 block with its four neighbors and a global summary. Learn a deterministic image correction to an even blend of projected and row colors. Estimate one linear whitening transform on the raw residual and a second on the difference from the learned mean.
3. A vector holds 108 values, all four times and three color channels for one block. Interpolate between normal noise and a normalized training vector. Factor out the analytically known Gaussian velocity, learn its residual, then integrate from new noise. A zero residual network reproduces the Gaussian comparator at every step count. Use the same eight noise draws for the seven drives and the matched controls. This avoids a command advantage from different random draws.
4. Run two, four and eight explicit updates with midpoint times. Use the development panel to choose the lowest energy score and the strongest simpler comparator. The averaged-command control removes the differences in predicted motion, image transformation and viewing support together. A separate control pairs each forecast with the measured result three slots away, modulo seven.

## Reading the numbers

Lower energy and lower average RMS error are better. A deterministic prediction has zero spread, so those scores coincide for a single forecast. The energy score tests a distribution. Mean error tests one point estimate. A better distribution need not have the lowest point error. Retrieval compares each measured clip with all seven predicted means, awarding fractional credit at ties. Perfectly indistinguishable forecasts get 1/7. One start contributes one row even when 56 generated clips are evaluated.

`inside` and `inside_or_equal` bracket the measured frame-average RGB intensity between the smallest and largest of eight draws. Under independent exchangeable continuous sampling the expected rate is 7/9. This is a marginal diagnostic. The spatial and temporal scores are RMS errors in predicted mean absolute neighbor differences. The block samples have independent initial noise, so they can miss coherent whole-image changes or create seams. A stereo support failure can still produce an attractive sample. Neither realism nor a low image score establishes contact safety.
