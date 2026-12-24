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
