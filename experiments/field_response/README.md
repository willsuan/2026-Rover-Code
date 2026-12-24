# Predict vehicle motion on recorded commands

[Design and split](PROTOCOL.md) · [Results](RESULTS.md) · [CU recording inputs](../../tools/rover_lab/sensor_bag.md)

This experiment uses the [published DRIVE tables](https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets) to compare algorithms for two-second local motion prediction. It is a laptop study with three other platforms. None of the three calibrations matches the CU rover.

## Reproduce the experiment

Get the two numeric tables for each platform from the data owners. Keep them outside the source tree. Put the six files in `$data` using these lowercase names.

| Vehicle | Source | Transfer |
|---|---|---|
| Husky | `husky_tile_dataframe.pkl` | `husky_snow_dataframe.pkl` |
| HD2 | `hd2_tile_dataframe.pkl` | `hd2_snow_dataframe.pkl` |
| Warthog | `warthog_gravel_dataframe.pkl` | `warthog_ice_dataframe.pkl` |

[The importer](data.py) supports those exact six byte sequences. It verifies the sizes and SHA-256 hashes, examines literal blocks, checks the label order and placement map and extracts known numeric columns. It never unpickles a Python object. If the owners change a file, check the schema and split again before defining another study.

Use a disposable Python 3.11 environment from the repository root. The recorded training run used the CPU, NumPy 1.26.4 and PyTorch 2.8.0. The numerical reader does not need PyTorch. Change the first path and choose an unused output directory.

```sh
data=/path/to/drive
run="$(mktemp -d)"
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q experiments/field_response
python -m field_response.base "$data" "$run/fits"
python -m field_response.lag_audit "$data" "$run/delay.json"
python -m field_response.train "$data" "$run/fits" "$run/fits" husky hd2 warthog
python -m field_response.forecast "$data" "$run/fits" "$run/fits" "$run/paths"
python -m field_response.evaluate "$data" "$run/fits" "$run/fits" "$run/paths" "$run/results.json"
python -m field_response.timing "$data" "$run/fits" "$run/fits" "$run/ms.json"
```

Use `--verify` on each step except timing for an exact repeat. Floating point results can depend on CPU libraries. A numerical match across platforms needs a declared tolerance and a comparison to saved paths. For a development check append `--pilot` to training, prediction and scoring, using separate training output, path and result folders. It runs four epochs per seed, uses the same source baseline and only scores development rows.

Each `.bin` is a contiguous little-endian float64 array. The corresponding JSON declares the method axis, row order by group, 40 instants and three coordinates in x, y, yaw order. Every group has three rows. The first is a transition. `forecast.py` accepts only a request at prediction time and stores all paths before `evaluate.py` scores the aligned reference. The evaluator verifies the file digest, relevant source files, models, schedule and table identity. Replaying `forecast --verify` also checks numerical predictions, which a digest alone cannot establish.

## Transfer to team software

The useful part to transfer is the test design. Retain measured wheel rates including individual side disagreement, request and application timestamps, IMU and independent poses. Define the physical meaning of each channel first. A throttle request cannot substitute for a calibrated wheel rate. The public recordings do not give independent application times. No delay fitted here belongs in a stop budget.

Build a new data adapter and a measured drive model for CU before comparing learned corrections. Fit by recording, exclude adjacent maneuvers at boundaries and evaluate under a changed load or surface. Keep every start and stop in the comparison. Test an actual trajectory reference withheld from the algorithms. Evaluate path, turning, settling and worst misses before considering closed-loop testing in simulation. Recheck after changing mass, tires, wheel control or time synchronization.
