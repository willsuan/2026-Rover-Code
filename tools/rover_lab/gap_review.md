# Where was the rover when images returned?

[Preparation and clocks](visual.md) · [Import a bag](sensor_bag.md) · [Experiment](../../experiments/visual_motion/reacquire/PROTOCOL.md) · [Extra check](../../experiments/visual_motion/reacquire/WIDE.md)

Read a completed recording in its original order. Compare the original stereo observer, a learned correction applied when the camera returns and a search that checks distant matches in both time directions and a [fourth option](../../experiments/visual_motion/reacquire/COMPETING.md) that preserves a credible local match. All four use issued side commands and body rotation during image loss. This isolates how well two images can recover translation. Even when six wheel channels are present, these estimators use **zero** wheel channels. Inspect the separate [wheel review](rates.md) before interpreting a difference.

## Reproduce an example

Use the [offline environment](../../OFFLINE.md). The review itself uses Python, NumPy and OpenCV with the repository on the module path. Only the example generator needs the simulator. Use a new folder.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d=run/return-357
python tools/rover_lab/make_visual_fixture.py "$d" --index 357 --variant gap --layout none
python tools/rover_lab/gap_review.py "$d" "$d/gap-review.json"
python tools/rover_lab/gap_review.py "$d" "$d/gap-review.json" --reference "$d/reference.json" --score "$d/gap-score.json"
```

Append `--verify` to rerun each step against its existing files. Current output formats are `gap-review-2` and `gap-score-2`. Use `--v1` for both passes when reproducing an earlier three-way report. Choose different paths for the new files. On an imported recording choose the directory containing `rates` data, `body.json` and `frames/` as described in [the recording specification](visual.md). Require the same rectification, 192 × 120 crop, usable rows, optical parameters and measured rigid mount as the [model profile](../../experiments/visual_motion/profile.py). Use the general stereo review when calibration differs. Never relabel an incompatible camera to force the test.

Keep the independent poses outside the sensor inputs. Scoring recomputes and compares the saved estimates before opening the reference. The first pass works with no reference file.

## Read an event

The synthetic slip example loses slots 10 through 17. Eight lost exposures leave **nine** adjacent intervals without images. Slot 9 and slot 18 are 900 ms apart. At 18 the estimated correction is about +76 mm forward and +19 mm left in the horizontal frame at slot 9. Its estimated weight is 0.933. The distant check reports `inside`, keeping the original local result.

| Error in the horizontal plane | Original | Learned | With distant check | Preserve local |
|---|---:|---:|---:|---:|
| At return | 91.0 mm | 12.9 mm | 12.9 mm | 12.9 mm |
| At end of motion | 95.0 mm | 24.8 mm | 24.8 mm | 24.8 mm |

Compare `wide` and `retained` on each event. A `local_support` reason means the wider proposal passed its two-way check but the original near peak also passed the fixed stereo test. In that case the fourth track takes the learned local correction for this event. Each track retains its own accumulated offset across events. An `unavailable` reason means no wider search ran.

Every event retains both endpoint identities, file hashes, exposure stamps, clock bounds, availability stamps and the reason for each refusal. An empty reason denotes use of that candidate. `returned` identifies the exposure slot. Read `after.ready_ns` for availability. The report associates each estimate with the measurement time. It does not measure processing or transport delay. Offsets change current and subsequent positions only. Yaw, velocities, earlier estimates and issued requests are unchanged.

An initial or trailing gap without two bounding images produces no event. A gap beyond twelve skipped exposures or an excessive estimated displacement leaves the prior in place. A delivered pair can also be unusable. Inspect `missing` and the optical flags separately from `lost`. A report with no events says nothing about tracking accuracy or whether the rover moved. For example, the striped version of this same motion has zero losses and 581.1 mm of endpoint drift for all four methods. These are deliberate synthetic examples. The reader has no live connection, cannot authorize motion and cannot establish accuracy on CU hardware.
