# What if the outer pixels are off by one?

A single indexing error can shift many apparent edge points in the same direction. Counting more nearby measurements may make the evidence look stronger while preserving the fault. This separate synthetic test asks how an explicit bound on that error changes the earlier [wider depth comparison](../edge_witness/README.md).

[Registered design](PROTOCOL.md) · [Results](RESULTS.md) · [Original static-depth challenge](../static_witness/README.md)

The sensor extension remains **hypothetical**. Every request, central measurement and physical outcome comes from the same earlier experiment. The peripheral width here is 224 pixels. None of these observations count as independent additional transfers.

## Why enumerate 25 interpretations?

The calibration survey is assumed correctly indexed. Each eye's outer stream can subsequently be unchanged, shifted by one column either way or shifted by one row either way. One offset applies to all exposures and all pixels of that eye. Two independently affected eyes give 25 possible pairs. The proposed camera transform itself stays fixed.

The [reviewer](ambiguity.py) precomputes the five ray maps per eye, including expected tabletop depth. In each interpretation a changed angle can alter which measured depths count as positive surface returns. A ray crossing the crop boundary, entering the native image or lacking enough positive measurements is unknown. Retain the original surveyed side of each ray. Compute spatial groups on the resulting plane intersections. Merge the group identities of both eyes for every assignment pair before counting.

The [earlier geometric thresholds](../edge_witness/README.md) stay fixed. For each pair record the number of positive rays, groups contradicting identity, groups contradicting the proposed correction and groups just inside the candidate edge.

* **Grouped** and **strict** reuse the original indexing. Both the observations and these two decisions must agree with the earlier wider-field study for every unaltered packet.
* **Bounded** withdraws only if all 25 assignments contradict the correction in at least three distinct groups. It cannot introduce a new withdrawal relative to grouped. It can retain more incorrect readings.
* **Strict bounded** requires a single assignment with fewer than three contradictory groups for the proposal and at least three groups close inside the edge. Every assignment must also contradict identity in at least three groups. Positive support from one assignment cannot repair a contradiction in another. A reading can be consistent with both interpretations and still be withheld.

No method chooses a best angular offset. These are vetoes on previously admitted corrections larger than 1 mm on the 250 mm survey disk. Earlier holds remain holds. No action is authorized.

### Counterfactuals

The evaluator regenerates the original rays at 224 pixels and checks each corresponding packet digest before using a new decision. The extra controls use the same physical state, angles and noise at each reported instant. A pair of directions below gives the true sample offsets in column, row order. The reviewer never sees those directions.

| Additional control | First eye | Second eye | In the assumed set |
| --- | --- | --- | --- |
| Mixed | +1, 0 | 0, −1 | Yes |
| Opposite | −1, 0 | 0, +1 | Yes |
| Diagonal | +1, +1 | −1, −1 | No |
| Double | +2, 0 | +2, 0 | No |

Mixed also applies to the smaller common error and the correlated outline challenge. A moving perimeter can remain perfectly compatible with a bad reference in either indexing scheme. The model does not cover arbitrary distortion, wrong timestamps, independent frame-to-frame shifts or an incorrectly surveyed support.

## Replay a single packet

The [standalone reader](reader.py) accepts a folder from the earlier wider demo with a 224-pixel sensor. It uses the prior survey and performs no motion simulation. Here `e` points to the completed wider study folder.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
i="$(mktemp -d)"
python -m edge_index.reader "$e/demo/common" "$i/review.json"
```

Each array in `evidence` is a 5 × 5 matrix flattened in row-major order. The row indexes the first eye's offset in `offsets` and the column indexes the second eye. Entry zero preserves both reported angular grids. The four booleans in `withdraw` describe which policies withdraw a prior measurement. A prior hold or a negligible change has no evidence table.

## Reproduce the paired study

Use the same CPU environment as [the original trial](../static_witness/README.md), with `r` pointing to its archive and `e` to the separate wider study.

```sh
python -m pytest -q experiments/edge_index
python -m edge_index.trial "$r" "$e" "$i" matched appearance negative
python -m edge_index.score "$r" "$e" "$i" "$i/report.json"
python -m edge_index.demo "$r" "$e" "$i" "$i/demo"
python -m edge_index.bench "$i/demo" "$i/timing.json"
```

Use `--verify` on the reader, trial, score or demo to recompute its own outputs. For software pilots supply both pilot archives and append `--pilot --model "$p/model.json"` to the trial, score and demo commands. The benchmark accepts `--quick` for a shorter check and uses a fresh output path.

Each demo packet uses the original angle and range format. Separate `examples.json` contains the evaluation truth, simulated offsets, outline movement and decision tables. The benchmark checks the same decisions on decoded data and with packet decoding included. It excludes simulation, acquisition, preparation of fixed angular maps and the original optical review.
