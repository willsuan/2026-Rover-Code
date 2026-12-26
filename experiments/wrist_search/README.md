# Change the wrist heading when the planned release misses

A marker can be reachable while the end of a long tool would overlap a block. A different wrist angle changes where the head and fingers would land. This diagnostic searches for a feasible combination of turn and release offset with the same measured grasp.

**Only use this comparison for a task with free final orientation.** It optimizes the handle center. A tray, connector, fastener, slot or specified tool pose can impose additional orientation and approach constraints that these proposals ignore.

[Held comparison](PROTOCOL.md) · [Results](RESULTS.md) · [Fixed-heading baseline](../arm_direct/)

## Read one stationary camera record

Use CPython 3.11 from the repository root. The issued models are shared with the [earlier reader](../arm_direct/README.md#try-the-reader). No new fitting or actuator measurements are needed.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m grasp_revisit.recording fixture "$r/capture" --case empty --style clear --seed 1283102000
python -m wrist_search.reader "$r/capture" "$r/review.json" --marker-mm -3 5
python -m wrist_search.reader "$r/capture" "$r/review.json" --marker-mm -3 5 --verify
```

The fixed example illustrates the interface. For a replay that exercises a changed heading, use one of the comparison examples after the full run. Input is a paired nine-exposure record using the [same camera contract](../arm_direct/README.md#try-the-reader). A five-frame decision sees no later pixels for scoring. The marker is a requested world x,y displacement in millimetres, at most 12 mm from the nominal receiving center.

## Understand the search

The original grip and initial release remain available. An earlier grip hold has no release and cannot be reconsidered here. Inside each method family, an original forecast at or inside the requested 5 mm radius needs no search. An outside forecast can trigger a search when the three measured tool-center hypotheses are available.

For each candidate turn, rotate the marker into the new local axes and subtract the estimated geometric displacement. The camera family also recomputes a learned correction after changing just the turn feature. Turning can change the mechanical response in ways the prior model never saw. The geometric control uses no learned endpoint correction.

The two command disks constrain hand movement and the release offset. Each observed obstacle contributes forbidden rectangles for the parts of the tool and gripper. Only positions near enough to satisfy the requested marker matter for a replacement. The search discards rectangles outside that neighborhood and rejects turns where one obstacle covers it entirely. Final checks still use all measured obstacles and all three center hypotheses.

The guarded selector can shrink the command disks and expand the exclusion rectangles to obtain alternatives with more clearance. It also runs 15 endpoint checks around the chosen pose and requires the forecast with its estimated radius to fit the marker circle. A fallback retains the original, possibly inaccurate command. The explicit veto variants can instead withhold those requests.

In the JSON report, `grip` is the same camera decision used by all methods. Read the `geometry` and `camera` entries of `families` separately.

| Field | Meaning |
| --- | --- |
| `fixed` | Earlier projected command before a turn search |
| `trigger` | Its predicted distance exceeded 5 mm |
| `history` | Turns considered, local requests, uncertainty and search statuses |
| `options` | Proposals after original endpoint checks. Some fail the additional guard. |
| `indices` | A zero-based option index, the string `fixed`, or null for a refusal |
| `checks` | Number of successful probes out of 15 when tested. Null when omitted. |
| `landing`, `turn` | Release offset in world metres and commanded change from starting orientation in radians |
| `axes` | Multiply a world displacement column by this matrix to express it in the local release frame |
| `chosen_mm`, `request_mm` | Checked and desired release offsets in those local axes |
| `error_mm`, `radius_mm` | Predicted distance to the marker and the earlier model's empirical uncertainty, when available |

An index of zero selects the first option. A higher probe count does not establish clearance of a continuous trajectory. No command can be authorized by this file. The review reports `approval=false` and requires an independent custody and contact witness.

## Recreate the paired experiment

```sh
python -m pytest -q experiments/wrist_search
python -m wrist_search.trial "$r" matched appearance negative
python -m wrist_search.score "$r" "$r/report.json"
python -m wrist_search.demo "$r" "$r/demo"
python -m wrist_search.bench "$r" "$r/timing.json"
```

Append `--pilot` to each of the four commands after pytest in a fresh directory for a reduced run. Different methods often select identical commands. Every distinct chosen command is executed once per target start. The observer never sees these outcomes before choosing.

Inspect `demo/index.json`. Each example carries `evidence.families`, the original `capture_folder`, the two camera views and recorded physical `branches`. The top-level `indices` map methods to branches. They are separate from the option indices used by the search. A null branch represents an unexecuted request. Each measured branch points to a `domain` when a geometric envelope exists. Plot the two base `disks_mm` and `forbidden_xyxy_mm` rectangles in its own rotated axes. Insets are stored on the candidate record. The physical world marker is in metres. Use the separately recorded impact when a contact occurs between controller observations.

To reproduce one start from an existing archive, use `python -m wrist_search.demo "$r" "$r/one" --part matched --index 0`. To replay only the camera decision, pass the example's `capture_folder` and exact `marker_world_mm` to the reader.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/wrist_search/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
