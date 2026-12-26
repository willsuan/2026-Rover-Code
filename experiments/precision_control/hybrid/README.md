# A short camera outage during steering

[Locked design](PROTOCOL.md) · [Development screen](SCREEN.md) · [Controller and installation](../README.md)

**Status.** The [development screen](../RESULTS.md#a-separate-hypothesis-for-short-outages) is complete. This folder also contains the registered comparison and its tests. The new paired drives, first-return replays and timing passes below are a reproducible experiment to run next. There are no held results for this design yet.

The same stereo reader estimates position and body speed on adjacent 100 ms image pairs. A dropped exposure also breaks the interval ending at the first image that returns. This experiment tries a forecast while that velocity is unavailable and a separate position measurement at the first return. Every case is a disconnected computer simulation. Nothing here authorizes a drive during camera loss.

## What the candidate sees

Consider the assigned braking test. At 5.7 s the last adjacent camera estimate is available. At 5.8 s an expected stereo pair is missing. A supported history can reveal which delays and response times were plausible before the loss. Each new completed request and turn measurement then helps estimate the forward speed in that interval. The controller does not know when stereo will resume.

The [speed forecast](predict.py) starts from the existing response bank. The two sides may have different delays. When one side is less certain than the other, the measured yaw rate can also carry information about forward progress. A Gaussian update uses this relationship at each missing observation. It conditions only the latest speed on the measured turn history. No prior speed or request is rewritten.

At 6.6 s the next pair arrives. There is no adjacent image velocity yet. The [return estimator](sensor.py) tries one registration from the 5.7 s images to the 6.6 s images. It projects both stereo observations to a temporary ground plane, checks agreement of the spectral peaks and refines the displacement in both directions. This can revise **position only**. It subtracts the displacement already integrated by the speed forecast so it cannot count that progress twice.

At 6.7 s adjacent imagery is available again. The predictor is gone. At no time can a return override the independent physical veto. This example describes the assigned clock. Actual speed reduction, optical validity, contact, coast and arrival are measured separately.

## Reproduce

Use the [same environment](../README.md) with all three native extensions and `tools` on the Python path. Set `base` to the completed position study's output folder and `dest` to a new directory. Recreate the development screen from the **original Incumbent** physical histories. No second experiment or later road can enter this selection.

```bash
set -e
python -m precision_control.hybrid.screen "$dest/screen" --archive "$base/data" --primary "$base/results"
python -m precision_control.hybrid.screen "$dest/screen" --archive "$base/data" --primary "$base/results" --verify
python -m precision_control.hybrid.archive "$dest/data"
python -m precision_control.hybrid.archive "$dest/data" --verify
python -m precision_control.hybrid.score "$dest/data" "$dest/results"
python -m precision_control.hybrid.score "$dest/data" "$dest/results" --verify
python -m precision_control.hybrid.review "$dest/data" "$dest/results" "$dest/review" --full
python -m precision_control.hybrid.review "$dest/data" "$dest/results" "$dest/review" --full --verify
```

Use isolated output folders and add `--pilot` to the archive and score commands for wiring checks. A pilot cannot qualify. It may have no events selected for review. Two identical generations in fresh processes should agree byte for byte on one build. The audit regenerates the survey and independently checks model inputs, timing, decisions, requests and physical labels. It also compares every policy against itself when only imagery changes.

## Evidence dictionary

The [main outcome columns](../README.md#data-dictionary) apply, except `supported` here counts **adjacent** optical observations only. A first-return registration is reported separately. The same identifiers refer to different roads across studies. Use study, panel and index together. Rates retain all assigned requests. Motion errors, support and speed changes use departures.

| Additional columns | Meaning |
| --- | --- |
| `changed_ms` | First issued request differing from Incumbent on this panel |
| `image_delta_ms`, `request_delta_ms` | First changed exposure and first changed request against this policy on the same combined road, when only imagery changes |
| `first_gap_ms`, `receipt_ms` | Assigned first omitted slot and first returned exposure. A refused start retains these times |
| `anchor_support`, `forecast_slots` | Whether the history before the loss supported a forecast, and how many completed intervals actually used one, including the first return if eligible |
| `return_code`, `shift_m` | First return decision and magnitude of the applied map translation, in metres |
| `last_native_m`, `last_m` | Horizontal displacement error on the last missed slot for the native estimate and reported estimate on the same motion |
| `return_native_m`, `return_m` | The same displacement errors at first receipt |
| `before_mps`, `after_mps` | Mean absolute forward-speed errors on that drive's missed intervals. Both use the actual interval displacement projected at the simulated midpoint heading |
| `request_drop_mps`, `speed_drop_mps` | Mean side request and measured planar speed reductions from the 200 ms ending at the anchor to the 200 ms ending at first receipt |

Blank change times mean no event or no assigned comparison. Original independent draws and changed mechanics have no matched image intervention. A bounded loss has no motion diagnostics on a refusal. Uninterrupted inputs and fully blind inputs have no bounded loss or return. The status codes distinguish inhibition (`H`), no return correction by design (`N`), expired anchor (`X`), implausible displacement (`O`), weak support (`W`), failed fit (`I`), unreliable fit (`U`), inconsistent geometry (`D`), accepted (`A`) and accepted with clipping (`C`).

The separate development CSV records the number of active slots through first return, the pre-loss support flag and four errors per hypothesis. These are final and mean horizontal displacement over the missed slots, absolute forward-speed error averaged over those slots and horizontal displacement error at the first return. They use the earlier combined histories only. No action changed in that screen.

In the full review, each articulated track includes the [same body poses](../README.md#export-for-visualization) and an extra `motion` object. Speed arrays are in m/s. Each starts with a null launch entry and continues at 100 ms intervals through 8.2 s. `actual` is the withheld simulation score. `estimate` and `prior` are the chosen and native speeds. `request` is the signed mean across sides and issued ticks. A character of 1 in `forecast` marks a prediction. It never counts as an optical observation.

## Inspect the turn correction

Move the slider to **Before loss** and then **Last miss**. The fit becomes visible only after the first missing pair. The two 11 × 11 grids show which combinations of command delay and response time best matched the left and right effective speeds before the loss. The fitting procedure uses the same response bank as the controller. The distributions stay fixed while the camera is unavailable. The speed calculation changes as issued requests and gyro measurements become available.

**Delay fit** is forward speed from those weights alone. **Turn effect** is the extra change suggested by the measured yaw rate history. **Used** adds those two quantities and limits the change relative to **Native**. If the two sides have the same fitted uncertainty, observing a turn alone gives no forward correction in this model. The displayed fit cannot determine the actual motor constants or bound physical error.

The offline export's `inference` section records the last pre-loss time, support flag and the fitted weights. Rows in `grid.left.weight` and `grid.right.weight` follow `response_ms`. Columns follow `delay_ms`. The two weighted means summarize the fit in milliseconds. `updates` has one row for each completed forecast, including a separately marked clipping event when it applies. A missing grid means no forecast was made. The [diagnostic reconstruction](belief.py) checks every displayed speed against the recorded value. The published viewer also contains the later observations and withheld physical scores for inspection. It exposes no interface to the controller.

## Time the two observers

Follow the [separate timing design](TIMING.md) after scoring. These fresh processes alternate order on each measured history and must reproduce identical estimates.

```bash
python -m precision_control.hybrid.timing "$dest/results" "$dest/timing" --root "$dest/data"
python -m precision_control.hybrid.timing "$dest/results" "$dest/timing" --root "$dest/data" --reverse
python -m precision_control.hybrid.timing "$dest/results" "$dest/timing"
```

The final command checks the recorded durations and cohort without rerunning the clocks. Each timing file records elapsed nanoseconds for construction, followed by the 82 updates. It reports total and per-phase distributions in milliseconds. `timing-streams.json` lists both source histories per departure, their common prefix, input hashes, output hashes and separately counted refusals. Exact latency is not reproducible. The paired output identities are.
