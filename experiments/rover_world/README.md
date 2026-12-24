# Rover motion world model

Forecast the next two seconds of motion under alternative left and right wheel-rate requests. This small, action-conditioned model evolves a latent state and a planar body pose. It predicts motion and encoder response. It does not synthesize photographs, infer goals, or send commands. It is an offline research tool trained on **other vehicles**.

Read the [experiment protocol](PROTOCOL.md) before interpreting a score. The [DRIVE authors](https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets) provide six tables. Download them under their original `*_dataframe.pkl` names in a directory outside the repository. The loader accepts the specific archived file hashes only. It extracts the numeric buffers directly and never calls a pickle loader. New releases require a new layout audit.

## Run locally

Use a separate Python 3.11 environment from the repository root. The tested CPU environment used NumPy 1.26.4, PyTorch 2.8.0 and pytest 8.4.2. PyTorch is required only for training and consistency tests. Limit nested math-library workers when running several jobs. Set `DRIVE_TABLES` to the local data directory.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m rover_world.dataset "$DRIVE_TABLES"
python -m pytest -q experiments/rover_world
python -m rover_world.train "$DRIVE_TABLES" run/motion --seed 137 --threads 3
```

Every training run uses a new directory. `learning.jsonl` contains epoch losses. `weights.npz` holds numeric arrays and `model.json` records the selected epoch, digests, calibration, recipe and platform contexts. The training path also accepts `--device cuda` where an appropriate PyTorch installation and compute allocation already exist.

## Read a prediction

```python
import os
from rover_world.dataset import load, split
from rover_world.predict import Model

name = "husky_tile"
dev = split(load(os.environ["DRIVE_TABLES"], name))["dev"]
model = Model.load("run/motion")
paths = model.predict(name, dev.query)
print(paths[0, -1])  # x [m], y [m], continuous heading change [rad]
```

`Query.initial` has shape `(B, 2)` with measured wheel rates in rad/s. `Query.commands` has shape `(B, 40, 2)` for planned rates, left then right, every 50 ms. Every output starts in its own body frame. The first predicted point is 50 ms ahead. Do not substitute a body velocity, motor duty, or future measured wheel stream. A hypothetical plan outside the fitted maneuver distribution has no measured accuracy guarantee.

## Design

The [baseline](kinematics.py) first fits body rotation, then uses the resulting orientation to regress translation. It integrates a constant body twist exactly over each step. The [actuator fit](actuator.py) estimates delay, rate limits and saturation from training encoders. Two independently identified priors inform a gated recurrent unit. The network rolls forward without feeding in any future measured pose or encoder values. It learns corrections to the body twist and predicts auxiliary wheel speeds. A stationary zero-input query stays at zero. A mirrored training example swaps wheel channels and negates lateral translation and yaw.

Training chooses the epoch minimizing development endpoint loss scaled by each recording's training motion. [NumPy replay](predict.py) implements the recurrent equations directly. The tests exercise continuity across full turns, curves, strict prefixes, encoder prediction, export parity and damaged weights. Any deployed system would need measured CU command units, timestamps, feedback, geometry and new vehicle-specific evidence.
