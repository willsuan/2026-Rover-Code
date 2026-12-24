# Replay a 12-bit ambient logger

[Site archive](../../README.md#inert-landscape-records) · Proposed bench profile

An ambient reading in the original landscape format is a supplied value. The extension below checks how a recorded instrument produced a value. It has no connection to a physical device. The profile, timing and thresholds are synthetic engineering assumptions to test the interface. The instrument owner must qualify the actual logger, timing, placement, range, hysteresis, noise, uncertainty and response to changing air temperature.

## Acceptance design

* Keep two original UTF-8 files, reference observations and an acquisition. Bind both to the operator's run ID, epoch, logger ID and power-on session. Retain acquisition site, subject, capture, calibration ID, sample sequence, source and receipt milliseconds, status and ADC counts. Use a single synchronized monotonic clock domain in this profile. No estimated timebase conversion or completion from a previous session.
* Expect 21 successive readings, nominally 1,000 ms apart with 50 ms tolerance, within 200 ms of receipt. The site timestamp is the last sample time. Withhold the value for any missing, duplicated, out-of-order, mistimed, late, non-OK, saturated or out-of-range sample. Preserve faults with the archive. An identity mismatch is an import error. A new capture requires a new sequence. No missing observation may be interpolated.
* Calibrate on five rising reference levels at least 5 °C apart, covering at least 30 °C. Each has nine repeats. Fit counts as a linear function of reference temperature. Use a common independent standard uncertainty for each reference level and a common systematic offset uncertainty for the whole reference instrument. Model repeat count noise as independent with a pooled standard deviation and a quantization floor. Hold out three intermediate reference levels before and after the visit. Check absolute errors ≤0.25 °C, before-to-after change ≤0.20 °C, span, monotonicity, repeatability, linearity and the observed count domain. The after-check makes this an offline calculation.
* Compare the last measured count, causal five-reading median and exponential smoother with weight 0.25. Use the median for this profile. Require a stationary tail and combined standard uncertainty ≤0.20 °C. Report calibration coefficients, covariance, residuals, repeatability, checks and individual uncertainty contributions. Preserve a single-reading noise budget and a quantization term for the median. Model a common offset explicitly. No statistical reduction for the systematic term or for correlated repeats. The uncertainty estimate applies only to the declared static model. It cannot cover a biased transfer standard, sensor self-heating, enclosure effects, unknown air motion or lag.
* Run synthetic acquisition fixtures with separate random draws for reference and visit. Record error on independent targets, empirical fractions inside one and two reported standard uncertainties, within-window and step response for all three estimators. Include warm and cold offsets, timing faults, saturation, nonlinear calibration and a subsequent shift. Check that two complete sites can be recovered after interrupted publication and that old supplied values stay distinguishable. Repeating a recording or assigning an instrument to the wrong site cannot count as independent evidence.

The [NIST uncertainty guidance](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-5-combined-standard-uncertainty) describes combining uncertainty components with their covariance. The fixture uses a first-order propagation under explicit assumptions. It has no traceability claim or coverage guarantee.

Use seed 570361 for 2,048 independent static episodes. Match all methods within a capture, including offsets and measurement noise. Score signed error, mean absolute error, 95th percentile absolute error and RMSE against the generated target. Keep withheld episodes in the availability count. Use a separate 512 draws with a ±4 °C ideal sensor step after the eighth sample. Measure the first reading within 10% of the final value and check whether the stability gate catches a later step. Step lag isolates filtering. A real probe's thermal lag is additional. Use 32 draws per declared trace fault and repeat ten two-site publications with interruption. Keep seed 570379 for short pipeline checks.

## Run the example

Use the [offline environment](../../../../../tools/offline/README.md). Put `ros2_ws/src/rover_replay`, `ros2_ws/src/perception` and `tools/rover_lab` on `PYTHONPATH`. Let `r` be a fresh directory outside the checkout.

```sh
python -m rover_replay site demo "$r/ambient" --calibrated
python -m rover_replay site check "$r/ambient/archive" virtual-789 station-1 station-2 \
  --calibrated --report "$r/reopened.html"
python -m rover_replay inspect-site "$r/ambient/archive" virtual-789 station-1
python -m rover_replay site unpack "$r/ambient/sources/station-1/ambient.json" "$r/log"
python -m rover_replay site ambient "$r/log/reference.json" "$r/log/acquisition.json" "$r/ambient.json"
cmp "$r/ambient.json" "$r/ambient/sources/station-1/ambient.json"
python tools/rover_lab/ambient_bench.py "$r/ambient-bench.json"
python tools/rover_lab/ambient_bench.py "$r/ambient-bench.json" --verify
```

Use the unpacked files as a schema example. An acquisition declares its own run, site, inert subject, capture ID, epoch, source, boot, calibration ID and digest of the exact reference bytes. The reference must contain the same logger session and all checks. The log and reference each have a 64 KiB limit. JSON numbers representing counters and milliseconds must be integers. The `count` field permits an explicit `null` to retain an invalid read. The only accepted status is `ok`.

The `site ambient` command packages both originals and prints a proposed capture entry. Retain that entry under `captures` in a new visit's `site.json` and import that directory with `site import`. No original visit is modified. Format errors and mismatched identities are rejected. Trace faults produce a packet, a nonzero status and a withheld value. When a visit is sealed, an instrument calibration ID cannot be reassigned within a run and a power-on sequence number cannot be claimed by another capture. This checks recorded identity and consistency. Independent bench custody and clock verification remain necessary.

Old supplied values still open normally. Use `site check --calibrated` to require trace evidence. An incomplete visit emits no valid `SiteReading`. Its ROS timestamp on success refers to the **last acquisition**, not the time when the post-check became available. A five-point window includes four earlier readings. Keep these retrospective records out of control loops.

## Calculation

The calibration predicts counts from reference temperature with one slope and an intercept centered at the average of the five references. Fit by least squares. The residual variance with three degrees of freedom cannot lower the budget below the expected uncertainty in the mean of nine counts plus the independent reference contribution in count units. Centering makes the fitted center and slope uncorrelated under the assumed equal variances. Report the covariance in center-count and counts-per-degree order.

Invert the line at the median count. Propagate the fitted terms, shared reference offset, repeatability and digitization in quadrature. Keep the larger of pooled fit and last-nine variance, with a floor of one twelfth of a squared count, and separate that floor once. For this fixture only, add a rectangular drift allowance based on the largest absolute change between paired checks. This allowance is a heuristic, not a statistically proven limit. It can miss a transient between checks. Reject a tail range above 0.60 °C or a change over 0.20 °C between medians of its first and last three. The profile also checks gain (10–100 counts/°C), maximum fit residual (0.20 °C), replicate scatter (0.15 °C) and a 30-minute bracketing interval.

## Measured on generated inputs

All 2,048 static readings were available. One reported standard uncertainty covered 1,655 measurements and twice that uncertainty covered 2,026. This reflects how the synthetic noise and conservative budget interact. It does not establish a confidence level for a field device.

| Estimator | Mean absolute error °C | 95th percentile °C | RMSE °C | Samples to 90% of step |
|---|---:|---:|---:|---:|
| Last reading | 0.0442 | 0.1043 | 0.0550 | 0 |
| Median of five | 0.0407 | 0.0998 | 0.0508 | 2 |
| Exponential, weight 0.25 | 0.0393 | 0.0957 | 0.0489 | 7–8 |

The smoother gained 0.0013 °C over the median on static data and lagged by another five or six samples on all 512 steps. Keep the median for the replay profile. The quality gate withheld all 512 additional late steps. All 352 trace faults withheld a scalar and 64 clock or device substitutions failed identity checks. Ten two-site exercises recovered both interrupted publications and reproduced the exchange records. Full bench SHA-256 `5b9878dd8fa6aa8b794d5c739af8a05218f2cfaaee87a9bc1b9dd3599434391c`.
