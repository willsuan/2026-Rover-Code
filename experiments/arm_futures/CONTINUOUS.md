# Can the arm aim between release templates?

The [first study](PROTOCOL.md) ranks at most six already permitted releases. A marker between templates might be unreachable at 5 mm even with a perfect ranking. This follow-up allows a new release within the same geometric limits. Its direct inverse predicts a continuous offset. A latent model searches over proposed offsets. Both use the same initial lift and physical checks. This is a small experiment in goal conditioning and predicted effects, with no pretrained policies or actual commands.

The primary contrast is direct inverse versus latent search on the matched 5 mm objective. Compare each against continuous geometry and the geometry template baseline. Also test whether the [shared correction](BIAS.md) suffices. Evaluate negative results, failure costs and processing time alongside accuracy.

## One marker per trial

Use disjoint seeds for three new groups, beginning at 1286100000 for 192 matched starts, 1286101000 for 192 shifted starts and 1286102000 for 72 non-targets. Use the same [balanced schedule](trial.py) of appearances and obstacle layouts as the first study. Twelve-case pilots begin at 1286120000. Draw one marker per start uniformly in a world-plane disk of radius 12 mm at the receiving spot, independently of camera noise and grip geometry. Every method receives the same request. The grip, pickup and departure cannot depend on the marker.

Use the existing fits on 384 synthetic scenes and the same 96 development scenes, with no new optimization on the test data. The new inverse model trains on verified fit branches only. For a measured geometric offset c along the rotated shaft, command u and achieved local terminal coordinate y, use y as a hindsight goal. Present the measured state, image crops, actuator history, y and the nominal inverse y − c to the same [encoder family](models.py). Fit a bounded two-coordinate correction to the desired command u using smooth L1 loss with a transition of 3 mm. Maximum learned change is 9 mm per axis. Average the correction of three independently initialized networks. Use the same 48 epochs, optimizer, learning rates, seeds and batch sizes as the first study. Use every verified option in the batch. The supervision is in simulated millimetres. At test time the inverse only receives a requested marker.

## Candidate rules

| Reader | Source of the release |
| --- | --- |
| `first` | Usual measured release |
| `bank` | Nearest measured endpoint among the original legal templates |
| `bank_latent` | Latent retrieval on those templates |
| `bank_fused` | Nearest template with a shared offset correction |
| `analytic` | Subtract the observed center displacement c from the requested marker |
| `fused` | Also subtract the common correction from the calibrated kernel predictor |
| `inverse` | New continuous, goal-conditioned inverse network |
| `direct` | Search using the first study's goal-conditioned action scorer |
| `residual` | Search using predicted endpoints in physical coordinates |
| `latent` | Search by predicted representation distance to the marker |

The three searches use the same bounded two-dimensional grid. Center a 13 × 13 grid with 1.5 mm spacing at the analytic inverse. Clip offsets to a radial bound just inside 20 mm. Refine around the best first-stage point on a 7 × 7 grid with 0.25 mm spacing. Include the center at both stages. Rank all 218 scores using the same frozen networks, ensemble sizes and event terms as the template comparison. Evaluate no simulator state within that search. The camera and lift encoders can be shared across the command queries.

All flexible methods project the proposed offset onto the 20 mm disk. No model may change the pickup site or heading. Reconstruct the original clearance evidence from the same measured exposures. Require the original two-view handle-end estimate, correction no larger than 40 mm and radius no larger than 12 mm. From the nearest geometry template toward the requested offset, try fractions 1, 0.75, 0.5 and 0.25. Require the [same independent receiving-region screen](candidates.py) for each new offset, including the measured obstacle envelope, both plausible handle bounds, the wrist limit and the maximum 39 mm hand displacement. Take the first permitted request or retain the nearest template if none pass. Report how often this fallback occurs. One legal option is selected per policy. The screen tests a footprint in an otherwise surveyed receiving area. It cannot establish a continuously safe swept path.

## Physical pairing and timing

The original approach and effort regulator run with a free load. A held grip, non-target or failure before departure never starts another attempt. Charge an early failure equally to all methods. At departure pass only the previously specified pre-branch measurements to the decision code. Record and hash all chosen commands before scoring any alternative outcome. The original release supplies the shared lift. Its post-departure path, witness, contact forces and final position are unavailable to the selectors.

Run every distinct selected command through the same physics and independent release witness. Require identical control and slide traces through departure when a new command enters the simulator. Static fixture refusals remain failures with no synthetic path. Repeated commands within the same scene share a physical replay. Report unique simulated executions separately from policy-level outcomes. A successful transfer still requires the correct observed tool pixel, completed physics, independent verification and no unintended contact. Measure the 5 and 10 mm objectives in addition to those checks. Every hold, wrong-tool proposal, rejected transfer, lost grip and collision remains in its original group denominator. Report all changed incidents, gains and regressions. Use 4,000 paired whole-start bootstrap resamples of each difference and report matched and shifted results separately. The correction model's uncertainty calibration used template actions. Measure its coverage separately on new verified releases.

Measure end-to-end processing on a single CPU thread from decoded exposures to selection, including the original grip and template reader, shared control telemetry preparation, goal encoding, method-specific prediction and final screen. Keep inference after the lift separate. Include model and screening costs needed by each policy. Exclude loading weights, generating scenes, waits, physics, logging and independent scoring. Report simulated transfer duration separately from computation and give both CPU and wall times. No part of the benchmark controls a rover or validates hardware timing.
