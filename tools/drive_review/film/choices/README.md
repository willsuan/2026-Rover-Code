# Seven drives from one start

[Simulation design](../../../../experiments/action_latents/PROTOCOL.md) · [Camera experiment](../../../../experiments/action_latents/imagine/SELECTION.md) · [Other scenes](../README.md)

Use **Watch cut** for a short narrated-by-captions sequence. Leave it with Escape to try each drive in the same scene. The reader is self-contained after building. No robot, simulator, model download, login or web server is required for playback.

## Build and test

From `tools/drive_review` use Node 22 or later, npm and a WebGL 2 capable browser with native gzip decompression. For browser tests set `CHROME_PATH` to the Chromium executable if it is outside the [search paths](../../tests/browser.mjs). The lock file pins the build and rendering dependencies.

```bash
npm ci
npm run check
npm run choices:build
npm run choices:test
```

Open `build/choices.html` directly. For an MP4 install FFmpeg with x264, then render to a new filename. The exporter advances time at 30 fps and writes a companion JSON with the scene boundaries and input hashes. Video and browser rendering may vary with platform.

```bash
npm run film:render -- build/choices.html build/seven-drives.mp4 --width 1280
```

## Three checks to try

1. Choose **The narrow pass**, default action model, endpoint cost, forward goal. In support-only mode, drive C is the model's pick. Select D, then **Jump to strike**. Its front right suspension hit at 1.364 s in simulation. Compare C at two seconds. Inspect the gap between the amber forecast and the cyan body-center trace.
2. On **A missed strike**, replay D. Even three models that agree on position can miss contact. Compare endpoint, direct and latent choices for the same goal. Inspect the actual simulated result for a rejected proposal without changing the decision.
3. Choose **No stereo support**. The estimates are still visible for inspection. The decision stays at **Hold** for all five goals. The five starts were hand-picked from development after looking at outcomes. They cannot estimate failure rates.

Drag to orbit, Shift + wheel to zoom, 1–7 to change drive, Space to play and arrows to step. Hold Shift while stepping to move half a second. Select a future camera tile to jump to its timestamp. Each history shows four simulated exposures at 96 × 60. The generator produces four **24 × 15** predictions for the selected command. One row is the deterministic mean. Another shows draw zero, fixed before comparison. The target row is what the simulator actually rendered, with independent labels. All camera pixels are original synthetic samples. The textured 3D stage illustrates the mechanism and does not enter either model.

## Evidence

All 35 drives restore the same initial state within a start. Physics contacts are checked at 2 ms, articulated body poses are stored at 20 ms, requests and path records are at 100 ms and forecasts are at 500 ms. The viewer checks that the recorded pose transforms agree with the path in launch coordinates. A strike is a non-tire contact with normal force over 1 N. The display interpolates the body transforms between available samples. The first strike marker uses the solver's measured time and contact point.

The strike score estimates the event over the next two seconds. The reported spread is the radial RMS disagreement between three independent forecasts of the horizontal position. It omits the additional 20 mm scale floor used in calibration. The support-only reader applies the measured depth support mask. The separate calibrated comparison, when present, additionally checks height and the predicted strike score. A screen can reject every option. No selection in the viewer is connected to a controller.

The packaged [examples](starts.json.gz) contain just five restored development scenes, their measured simulator views, forecasts, command histories, outcomes and generated views. The SHA-256 of the uncompressed JSON is `23544fd20f48462ab1f0ddbbb1327968ace2d196cf97b099b4a1e3b1b13cecf0`. The build checks that identity before packing, then the offline browser checks it after decoding. It also exposes the independent source and model identities in **Evidence**.

## Regenerate the examples

Use the pinned release of the [simulation and batch process](../../../../experiments/action_latents/cluster/README.md), including the development source, clean observation cache, learned camera generator and primary development forecasts. Use the original numerical environment for byte-for-byte checks. The three paths below name the root with `source/dev` and `observations/dev-clean`, the directory with `dev.json` and `dev.npz`, and the fitted camera model with `fit.json` and `field.npz`. Keep new outputs in a fresh directory. Run from the repository root with the native dynamics extension and experiment modules on `PYTHONPATH`.

```bash
set -e
: "${ROOT:?}" "${FORECASTS:?}" "${GENERATOR:?}"
work="$(mktemp -d)"
for verify in "" --verify
do
    python -m action_latents.scene_record "$ROOT/source" "$work/scenes" $verify
    python -m action_latents.illustrate "$ROOT" "$work" "$FORECASTS" \
        "$work/replay.json" --generator "$GENERATOR" --seal-scenes $verify
done
cd tools/drive_review
npm run choices:build -- "$work/replay.json" \
    23544fd20f48462ab1f0ddbbb1327968ace2d196cf97b099b4a1e3b1b13cecf0 build/rebuilt.html
CHOICES_FILE=build/rebuilt.html npm run choices:test
```

A change in compiler, simulation or tensor numerics can prevent exact regeneration. Report that mismatch. The checked-in data remain available without re-running the study. A calibrated export requires the original calibration file, its digest and the second model-selection identity together via `--calibration`, `--identity` and `--video`. Its output has a different digest. Use a separate HTML filename for it.
