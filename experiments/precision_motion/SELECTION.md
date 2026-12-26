# Lock the pose reader

[Decision rule](PROTOCOL.md) · [Model definitions and cost](FIT.md) · [Data split](DATA.md) · [Replay](REPLAY.md)

Choose **stacked at epoch 30** before capturing the new candidates on the test cases. Use this choice consistently for calibration, primary and shifted comparisons, timing and glare. This is a development result. The much smaller pilot picked a different reader.

The computer compared 16 fixed rules and six learned variants. The fit used 5,120 training presentations of 4,608 physical motions. Score each variant on the 2,304 development presentations using the previously specified weighted objective. This cost includes trajectory errors, tails and an ordinary-error penalty. The final three columns below are mean horizontal endpoint errors. All four numerical metrics use millimeters.

| Variant | Epoch | Cost | Ordinary | Low progress | Low progress with outage |
| --- | ---: | ---: | ---: | ---: | ---: |
| stacked | 30 | 21.121 | 5.328 | 17.082 | 8.030 |
| residual | 10 | 21.557 | 5.988 | 16.867 | 8.287 |
| hold | 20 | 22.676 | 5.493 | 17.148 | 8.115 |
| memory | 24 | 24.050 | 8.005 | 17.856 | 9.223 |
| instant | 20 | 25.878 | 8.219 | 20.270 | 10.017 |
| best fixed rule `direct_1_0.75` | — | 51.863 | 9.392 | 53.010 | 10.174 |
| coarse | 23 | 63.648 | 17.699 | 27.431 | 23.168 |

Residual alone has a slight advantage on the low-progress endpoint column. The combined cost favors using the earlier frozen 5 Hz reader as an additional proposal. The 37,130 parameters of the new component exclude that dependency. Its execution must count toward elapsed time. Use of multiple difficult appearances for the uninterrupted group and the nominal appearance for the outage group precludes attributing the difference between their columns to missing images.

## Identity

Fit 40 epochs on the CPU with Torch 2.8.0, batch size 80, seed 742267 for the winning candidate. The maximum validation discrepancy between the two numerical implementations for this fit was below 0.001 mm. Before reporting test results, require the repeated runs to reproduce these SHA-256 digests.

| Record | Digest |
| --- | --- |
| `stacked/model.json` | `c768c6e21c769cf67d44f542f6bdcd098170b2aa143b8138463cab25e67a3e9e` |
| `stacked/fit.json` | `150b4c183ef386eecde62ae650d3799aca56d2a7d923dfd1fa0ffbeb8b0bd7de` |
| `selection.json` | `64b72ef5b7e085244d1fcaff08829d501c30d9b5154d1b13a9ea7e5a24da67f1` |

The selection reader also recomputes validation scores from the original measurements. The criteria for advancement still compare against the 10 Hz targeted estimator on unseen motions. Neither a lower development cost nor a fitted confidence radius can replace that comparison.
