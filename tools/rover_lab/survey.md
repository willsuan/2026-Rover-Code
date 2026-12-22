# Score a stationary post recording

Use a fixed camera, an independently surveyed reference, and an observation-only run made by [the replay tools](README.md). This is an offline comparison of a visible point in the **left rectified optical frame**. It cannot establish rover clearance, orientation, rest or a completed mission. The synthetic arrival fixture has an incompatible decision path and is deliberately excluded.

## Keep truth and inference separate

1. Keep the raw recording, clock validation, survey, camera calibration and identifiers immutable. Choose the scoring groups and conditions before looking at the observer's results. Record the image, ground truth and software revisions separately. Hold out entire setups for final evaluation.
2. Run from the repo root in the standalone replay environment. Set `CAPTURE` to the existing recording directory containing `run.json` and its image archives. Create the survey **outside** that directory.

```sh
out="$(mktemp -d)"
python tools/rover_lab/score_post.py "$CAPTURE" --template > "$out/survey.json"
```

3. Have an independent reviewer complete the survey without any exposure to predictions. The reviewer supplies these fields.

| Field | Required information |
| --- | --- |
| `origin` | `recording` or `synthetic`. The identifier alone cannot prove a real source. |
| `setup` and `survey_revision` | Physical setup and independent survey revision, including how the reference was located and transformed. Keep supporting files separately. |
| `group` per sample | A predetermined condition such as `clear_1.5_to_3m`, `glare` or `wrong_id`. |
| `expect` | `point` for an intended usable view, `reject` for deliberately invalid or absent targets. No unlabelled rows. |
| `optical_m` | For `point`, [right, down, forward] in metres to the visible marker centre in the named optical frame. Keep `null` for a rejection. |
| `uncertainty_m` | A nonnegative upper bound on the norm of the survey error including frame alignment. A standard deviation alone is insufficient. Use `null` for a rejection. |

4. Freeze the reference. Have the observer operator run inference without opening it. Pass the saved receipts to the scorer with the original folder. Use `set -e` or check every command's exit status before consuming the output.

```sh
export PYTHONPATH="$PWD/ros2_ws/src/perception"
python tools/rover_lab/post_replay.py "$CAPTURE" > "$out/receipts.jsonl"
python tools/rover_lab/score_post.py "$CAPTURE" \
  --receipts "$out/receipts.jsonl" --survey "$out/survey.json" > "$out/report.json"
```

## Read the denominators

A correct positive has Euclidean position error **plus the survey bound** at most 0.10 m. An accepted but inaccurate point counts as `outside`. A refusal on a positive counts as `missed`. Coverage and `within_fraction` divide by all positives. Conditional p95 statistics exclude refusals. A negative is correct only when refused. Report all false accepts, including those involving an apparently reasonable point. An empty denominator yields `null`. There is no automatic approval.

The scorer requires all samples in manifest order and rehashes the input bytes. It checks the camera identity through the manifest, declared epoch, frame, calibration, target ID, sample timestamps and both SHA-256 digests. New receipt fields require rerunning older replays. Digests catch accidental mixing. They cannot authenticate a data source or attest to measurement accuracy.

The denominator starts at the extracted pairs. Report unmatched input streams, gaps, dropped frames and any prefix limit from `extraction.json` separately. Frame counts are correlated within a setup. For a promotion decision compare separate dates, devices, lighting, poses, ranges and held-out locations. Retain the run and scorer output even when they reveal a failure.
