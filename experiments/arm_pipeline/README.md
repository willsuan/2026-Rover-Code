# From a grip proposal to a measured placement

This offline experiment connects [camera-based release planning](../arm_direct/), [nine wrist choices](../wrist_search/), [alternative grip checks](../grip_recourse/) and a separate [post-release observer](../static_witness/). Two optical streams and earlier stationary depth provide estimates. Simulated physics and the hidden disturbance are available only to the experiment and its scoring path.

[Comparison criteria](PROTOCOL.md) · [Results](RESULTS.md) · [Planner](planner.py) · [Offline reader](reader.py)

## What changes on a request?

The [planner](planner.py) compares four routes. **Fixed** keeps the earlier camera-only projected release. **Turn** can replace its heading when the predicted center misses the requested disk and a measured alternative survives the existing checks. **Contact** reconsiders only the earlier leverage or paired color holds, with all the original evidence requirements for an alternative. **Combined** uses the applicable choice. No policy changes both grip and release search on the same request.

A new heading is appropriate only for a task that permits free final orientation. A successful test of these choices does not establish clearance throughout a physical arm trajectory. Every selection here is a proposal. There is no motion or command transport.

The [terminal calculation](reader.py) separately validates an earlier and later camera packet, uses surveyed marks and servo history to check the reported reference, applies the existing stationary-depth veto and measures the placed handle. It checks [stationary geometry on demand](../surface_runtime/) and [bounds redundant stereo rotations](../pair_runtime/). Every fresh measured answer in the study is compared against both the previous single observer and the full reference.

## Review existing packets

Use CPython 3.11 from the repository root.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
q="$(mktemp -d)"
python -m static_witness.demo "$q/packets" --standalone --index 168 --conditions common moved
clip="$q/packets/static-matched-168-selected"
x=-5.648961377207909
y=5.7519228350719755
python -m arm_pipeline.reader "$clip-before" "$q/plan.json" --marker-mm "$x" "$y"
python -m arm_pipeline.reader "$clip-before" "$q/review.json" --after "$clip-common" --marker-mm "$x" "$y"
python -m arm_pipeline.reader "$clip-before" "$q/review.json" --after "$clip-common" --marker-mm "$x" "$y" --maps --verify
```

The example above reuses an earlier [synthetic release](../static_witness/RESULTS.md). It illustrates the interface and contributes no new trial. The first argument takes the synchronized, nine-frame paired RGB-D source. The optional `--after` argument takes its linked five-frame terminal packet with the existing survey, tracking and static metadata. This release package supports linked terminal review only on the synthetic contract. All results say `approval=false`. Verifying a measurement with `--maps` checks the same output bytes with a cached interpolation bank. Add `--prepare` to prepare the earlier depth even when this packet needs no correction.

In the output, `planning.choices` maps each policy to an action digest or a hold. `planning.actions` maps the unique digests to the proposed contact, offset, heading and forecast. Coordinates follow [the earlier release reader](../arm_direct/README.md). The optional `observation.result` reports the measured endpoint and any refusal. The binding checks the packets' identity, camera geometry and timing. It cannot demonstrate which action was executed. The field `executed_action_verified` stays false. The synthetic evaluation separately knows which physical branch it ran.

## Reproduce the registered study

```sh
python -m pytest -q experiments/arm_pipeline
r="$(mktemp -d)"
python -m arm_pipeline.ledger "$r" matched appearance negative
python -m arm_pipeline.score "$r"
python -m arm_pipeline.score "$r" --verify
```

The [simulation](trial.py) commits every proposed choice before starting any transfer. It measures each distinct chosen action once, reusing that physical record across policies. The [ledger](ledger.py) checks identical pickup histories on comparable wrist branches, sensor identities, release controls, endpoint data and held results. Completed blocks can be resumed. Add `--verify` to the ledger command to regenerate the deterministic physical records. Existing clock samples are retained. A fresh directory is required for a new timing run.

The [score](score.py) checks the complete saved ledger and timing receipts. It reports separate counts by policy, matched request changes and paired intervals. The post-release speed comparison uses the same command and sensor inputs for the two implementations. The additional end-to-end CPU total combines the camera planner and nominal terminal review of the combined route on each request. The secondary eager variant also charges the earlier source preparation when supplied. Simulation, image acquisition, transfer time, network and model loading are excluded. The summed wall samples are durations of those computation stages, not a deadline guarantee.

For the 36-request software pilot add `--pilot` to both commands in a different directory. All model weights remain fixed in both runs.

## Replay a selected branch

```sh
index=166
python -m arm_pipeline.demo "$r" "$r/example" --part matched --index "$index"
python -m arm_pipeline.demo "$r" "$r/example" --part matched --index "$index" --verify
python -m arm_pipeline.demo "$r" "$r/false" --part matched --index 131 --conditions nominal common
python -m arm_pipeline.demo "$r" "$r/false" --part matched --index 131 --conditions nominal common --verify
manifest="$PWD/experiments/arm_pipeline/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

The [replay](demo.py) checks the original record first. The resulting `example.json` identifies the shared source, marker, policy choices, exact executed branches, 3D traces, impacts, sensor folders and terminal observations. The proposed action and physical trace are separate. A hold has no trace. Use `--conditions nominal moved common` to reproduce the paired sensor stress on the same physical branches. Examples selected after scoring are illustrations.

The first command shows wrist correction on matched request 166. The second shows an admitted alternate contact on matched request 131. A disturbance carries the handle past 5 mm. Its nominal observation rejects the placement. With a coupled shift in the surveyed references, encoders and held request, the same physical branch receives a false confirmation.
