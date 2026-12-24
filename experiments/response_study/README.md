# How much response delay can be learned from the drive itself?

In the [first motion study](../rover_dynamics/RESULTS.md) a learned predictor reduced error on typical drives and struggled with changed actuator response. The [tracking study](../trajectory_study/RESULTS.md) found distinct failures on delayed, low-grip and stepped terrain. This experiment varies actuator and surface response independently on a flat surface. It asks how far recent wheel and yaw feedback can take us before the next approach.

## Observation contract

[The generator](drives.py) applies commands to the same articulated suspension and contact simulator for seven seconds. It drops two seconds of warmup to avoid giving the learner a known stationary state at every query. Next come two seconds of requested side velocities and measured end-of-interval angular rates from six virtual encoders and one virtual yaw-rate sensor. A candidate contains two more seconds of known side requests followed by one second at zero. A 100 ms request spans five 20 ms control ticks. A controller can also query a shorter horizon.

The only inference inputs are the two seconds of history and the candidate controls. At time zero the prior can use all observations through that instant. Each future pose must depend only on the candidate's prefix. Future end rates, body motion, coordinates, motor gains, time constants, transport delays and surface parameters stay outside the inference interface. The fixture uses no actual vehicle sensor. These are hypotheses about effective response, not identification of the CU motors.

## Physics comparator

For each side consider 121 pairs of transport delay and first-order time constant. [The kernel](kernels.py) integrates a delayed piecewise-constant request exactly over each block. The initial state is observed. Two past requests account for the part of the delayed signal still in flight. Subtract the already-realized initial contribution from their response. Preserve separate estimates of end velocity and block mean.

[The estimator](estimate.py) compares the predicted side speed to the median of three nominal tire surface speeds on that side. Use one- and four-interval predictions anchored in past measurements. Fit one regularized gain per grid point. Moderate the effect of large residuals and mix the modes using their fit and a broad common prior. An unexcited history retains a spread of possibilities. These weights are heuristic and cannot be interpreted as calibrated coverage. Estimate turn rate per unit side speed difference from the recent gyro with shrinkage and integrate body motion in the plane. The entire identification is reused across the action search.

## Reproduction

Use the [same pinned environment](../rover_dynamics/PROTOCOL.md) and one BLAS thread. From the repository root run the following. Exact byte replay is intended for the same CPU environment.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
parts="fit dev reference lag slippery combined"
python -m response_study.catalog run/response $parts
python -m response_study.catalog run/response $parts --verify
python -m pytest -q experiments/response_study
```

The full run uses 24,576 fit windows and 2,048 development windows. In four matched evaluation conditions, 2,048 independent request histories share the same draws for conditions that should stay fixed. Repeat those histories under longer actuator delay, lower grip and both changes together. Because training includes a broad range of lag and friction, these are held-out windows inside the modeled operating range. Keep the earlier narrow-training stress results intact.

## Two learned predictors

A history encoder summarizes 20 measured steps using a gated recurrent unit. A second recurrent model evolves a latent state from a proposed trajectory's successive inputs. It predicts the wheel rates, yaw-rate measurement and mean body motion at each interval. Integrate the predicted body twist on SE(2). A loss on the complete path, terminal error and per-interval rates supervises both the moving and coasting periods.

The **direct** version starts from the sensor history and learns the motion fields from scratch. The **hybrid** version also receives the inferred response statistics and causal predictions of the filter mixture. It learns corrections to these estimates. A smooth activity factor suppresses model bias near equilibrium. From exactly zero measured rates and no pending or new demand the predictor stays at rest. This convention cannot rule out external forces or an undetected slide.

Use one shared model across the original and left-right reflected inputs. Reflecting the chassis exchanges both wheel groups and negates the yaw rate. The mean longitudinal output is symmetric. Lateral and yaw outputs use the antisymmetric part. This guarantees reflection equivariance of the predictor up to numerical roundoff. The simulator has small mechanical asymmetries that the model may consequently miss.

```sh
for k in hybrid direct
do
  python -m response_study.train run/response "run/response-models/$k" "$k"
done
```

Append `--verify` for independent deterministic CPU retraining in the same environment. The export contains numeric coefficients and the training history. It checks all development steps against a [NumPy implementation](predict.py), including the predicted encoder and yaw channels. Inference needs neither PyTorch nor the simulator. Use the same conventions for side order, wheel radius and timestamps as in training.

## Compare transfer against retraining

[The protocol](PROTOCOL.md) compares the two recurrent models, two analytic references, the frozen adaptive model, and the same adaptive architecture fitted on rolling histories. Save the earlier [adaptive model](../rover_dynamics/README.md) at `$R/mobility/adaptive`, and the new split and outputs at `$R/response` and `$R/response-models`.

```sh
python -m response_study.baseline "$R/response" "$R/response-models/refit"
python -m response_study.evaluate "$R/response" "$R/response-models" "$R/mobility/adaptive" "$R/response-results"
```

Append `--verify` to each command in the same environment to verify the numeric export and score archives. Evaluation validates matching commands and a common training identity for the refitted models. Each conditions file contains the true path, estimated paths, excitation mask and selected endpoints under two feedback faults.

## Apply the terrain correction to the new base

A correction trained on the errors of the earlier model must not silently carry over to a different motion predictor. Recompute the predicted tire tracks in the [terrain fit partition](../terrain_forecast/README.md), then refit its height-informed ridge regression. Use only that fitting split. No controller or evaluation course is required here.

```sh
python -m response_study.terrain "$R/terrain" "$R/response-models/hybrid" "$R/response-height" "$R/response-models/height"
python -m response_study.terrain "$R/terrain" "$R/response-models/hybrid" "$R/response-height" "$R/response-models/height" --verify
```

The model loader checks the motion identity recorded with the correction. The second pass rebuilds every feature and compares the complete coefficient export in a fresh directory.

See [measured results and regressions](RESULTS.md) before selecting a model.
