# Causal mobility model study

## Decision

Select a short-horizon predictor for **offline** counterfactual planning and fault analysis. Selection requires better open-loop displacement and heading accuracy, explicit behavior under changing conditions, and a practical CPU cost. Improving a simulated endpoint is insufficient reason to command physical motion.

The [corpus](README.md#generate-training-and-evaluation-drives) is versioned separately from the learned models. Each drive restarts on a freshly drawn vehicle. All splits begin from rest followed by two seconds of action history. Cases are intentionally short. Long traverses, sensor drift and thermal limits require separate exercises.

## Input contract

Every prediction starts at a local pose of zero. Use 20 observed 100 ms intervals. Each contains two requested side speeds in m/s, six measured wheel rates in rad/s and independent yaw rate in rad/s at the interval's end. The 20 future intervals contain **only** paired requested speeds. An additional second at zero request can be scored separately. Each state prediction may depend on the observed history and the control prefix that ends at that state.

No future measurement, terrain identifier, physical parameter, payload, absolute pose, simulator seed, partition name or contact label enters the predictor. Preserve this rule for models with a learned hidden context. An intervention on any later action must not change earlier path predictions. When observations are masked for an ablation, identify it explicitly. Measurements here are idealized simulated signals unless a perturbation is specified.

## Comparisons

* Integrate nominal no-slip kinematics using the team simulation's 0.93 m track. Compare with a fitted dynamic response. Include a version that estimates local parameters from history and a nonlinear or learned alternative. Use the same support and units for every contender.
* Select architecture, training duration and all regression settings on the fitting and development sets only. Reserve the calibration split for diagnostic error intervals. Freeze configurations before measuring test accuracy. Treat any change after that measurement as a new experiment requiring fresh evidence.
* Primary outcomes are mean position error in metres and mean absolute wrapped heading error in radians at two seconds. Also give the upper tails, mean time-averaged displacement, and stopping behavior after one second of zero requests. Uncertainty in differences uses paired resampling of independent drives. Compare the four targeted stress cases against their matched reference by episode index. Give both the absolute errors and changes.
* Quantify the contribution of measured history against a model without sensor history. Check abrupt load changes and unseen delay, and separate these failures from numerical disagreement between implementations. Novel action sequences require a separate closed-loop test.
* A regression on field data, unexpectedly large residuals, disagreement between independent sensors or missing data must remain visible. No score can extend motion authority, prove free space or stand in for hardware validation.

## Filter comparison fixed on development

[response.py](response.py) fits the population response by regularized least squares over the 32,768 training drives and their mirror images. The mean model maps the last seven command pairs (700 ms) to estimates of side motion, yaw rate and the three body-twist components. The target body twist is the planar logarithm of consecutive poses. The logarithm preserves lateral motion and the forward integration follows an arc within each interval.

The adaptive version regresses a small change in the coefficients for each training drive. It retains the leading 24 directions of their second moment about the shared response. To identify a new vehicle, project just the measured encoder medians and yaw rate onto those directions, with regularization and a second fit that downweights large residuals. Missing excitation cannot identify a vehicle. With zero historical commands the estimated correction is exactly zero. The fit is local to the observation history and is reused for candidate actions. It never estimates an individual drive's coefficients from the motion it has been asked to predict.

A separate 1,536-drive pilot fit (seed 731) and the ordinary development split compared lag counts 4–10, ranks 2–32 and several regularizers. The chosen filter uses seven lags, rank 24, per-drive regression penalty 1.5 and context penalty 4. The rank-32 filter reduced pilot development mean endpoint error by 0.19 mm with 0.00004 rad lower heading error. Keep the smaller solve. The test comparison refits on the full training set. A learned model must beat the adaptive filter to earn its cost.

For each metric the [score code](scores.py) compares matching windows. After the zero request, report both absolute endpoint error and runout error. Runout subtracts the displacement at the start of the zero interval on each trajectory. Final speed and turn-rate errors compare average motion over the last 100 ms. None is a physical stopping bound.

## Learned alternatives

[The training code](network.py) differentiates through local identification. Each basis direction changes a linear response filter. A regularized least-squares solve estimates how much of each direction is supported by recent encoder and yaw observations. A second pass reduces the influence of large residuals. The learned parameters affect both how the model interprets the past and how it rolls forward. An optional two-layer nonlinear residual corrects each interval from its action prefix, linear forecast and inferred context. The residual decays to zero as the last seven actions vanish. This is an explicit finite-memory assumption.

Train the following variants to isolate contributions.

| Variant | Sensor history used for the path | Local filter | Nonlinear residual |
| --- | --- | --- | --- |
| `blind` | No | Shared coefficients only | Learned |
| `fixed` | Yes | Frozen population identification | Learned |
| `linear` | Yes | Learned identification | None |
| `adaptive` | Yes | Learned identification | Learned |

All use 100 ms samples and the same observation boundary. All fit only on training simulations. The development score is mean two-second position error in metres plus one metre per radian times heading error plus one quarter of mean displacement error over the preceding steps. Its weights are engineering choices. Report separate physical units in the final comparison. Train with a left-right reflection option and measured-history noise. At unit noise scale, use independent perturbations of 0.004 m/s on each side estimate and 0.009 rad/s on yaw rate, plus a per-drive offset at 40% of those scales. Nominal scoring uses unperturbed observations. The training noise is an assumption.

Use the [generation commands](README.md#generate-training-and-evaluation-drives), PyTorch 2.8.0 and a new training directory. The export has numeric arrays and a manifest. [NumPy replay](predict.py) loads no training framework. For a single shared history, `Model.load(directory).condition(history).predict(plans)` reuses the local solve across independent plans. Returned paths start 100 ms ahead. The measured-output estimates are two nominal tangential side speeds and yaw rate. Continuous pose is integrated by a separate body twist.

An initial pilot on independent synthetic data (1,536 fit and 384 development, seed 731) determined viable batch sizes and was compared on the main development split. Pilot results are outside final scoring. No comparison on the shifted or main test cases chooses a training recipe.

## Final panel fixed before evaluation

Use a common seed (457), batch size 256 and learning rate 0.004 with cosine decay. The residual width is 96 where applicable. Use half-scale synthetic reading noise during training. Select the lowest development objective among 64 epochs separately per variant. This common comparison follows the width-96 pilot. Only `adaptive` is the primary candidate. A comparison of additional seeds must preserve that distinction. Use a new directory for every training or evaluation run.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=run/mobility
for kind in blind fixed linear adaptive
do
  python -m rover_dynamics.train run/drives "$d/$kind" --kind "$kind" --width 96 --epochs 64 --noise 0.5
done
python -m rover_dynamics.evaluate run/drives "$d/score" "$d/blind" "$d/fixed" "$d/linear" "$d/adaptive"
python -m rover_dynamics.evaluate run/drives "$d/score" "$d/blind" "$d/fixed" "$d/linear" "$d/adaptive" --verify
```

[Evaluation](evaluate.py) verifies the four training manifests and shared population. It also checks that the corpus was generated with the same seed and simulator settings, that the paired series have equal sizes, and that their command arrays are identical. The output includes every time step of each local path and its reference. All primary comparisons use the same 4,096 test cases. Bootstrap each reported mean difference with 4,000 paired resamples. The repeated interventions are analysed separately. These numerical comparisons concern short simulated drives.

The four input faults perturb only history for the primary model. `noise` injects standard deviations of 0.04 rad/s per encoder and 0.01 rad/s in yaw. `gyro_bias` adds 0.08 rad/s. `late` shifts both measurement streams one interval, duplicating the earliest sample. `encoder` adds 3 rad/s to the left front encoder throughout. Compare to unperturbed results. Scores under deliberately damaged inputs diagnose sensitivity, and cannot authorize running with a known fault.

[Diagnostic envelopes](intervals.py) target 95% simultaneous coverage of both maximum Euclidean position error and maximum continuous heading error over 20 discrete future samples. Estimate two positive scales on development residuals. The constant version uses geometric means with a small floor. The conditional version fits regularized log-linear predictors to historical signals, identification residuals and the complete proposed action plan. It can see the whole plan to estimate **one range for the whole trajectory**. Each predicted state still uses only its control prefix.

On the 2,048 independent calibration drives, rank the maximum of the two normalized errors per drive, once per model. Use the one-based rank ceil(0.95 × 2,049) = 1,947. Evaluate nominal and shifted coverage and median radii without recalibration. A failure at any one of the 20 samples counts as an uncovered drive. There is no claim of continuous-time coverage between samples, or of coverage under distribution shift. The residual motion interval is outside this envelope.
