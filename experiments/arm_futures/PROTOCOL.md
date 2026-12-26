# Can a robot use the same lift to imagine several releases?

This experiment tests an action-conditioned joint embedding at a scale that can be audited on a CPU. The arm has just lifted a tool. Given the receiving marker and up to six legal release choices, which one will place the handle closest to the marker? Three learned policies share the same simulated contact, calibrated camera observations and recorded motor history. Each can only select an existing option.

The primary comparison is **latent retrieval versus nearest measured geometry at 5 mm** across 240 fresh starts. Secondary comparisons include a direct goal-conditioned scorer, a residual in physical coordinates, a linear model, a compressed student and transfer to other sensor settings. These are small local models. They test a design idea. The outcome embedding is learned from simulated terminal coordinates. No pretrained video, external policy, text prompt, real rover data or live arm connection is involved.

## Shared interventions

1. Use the frozen [stationary search and tail correction](../active_grasp/PRECISION.md). Two calibrated cameras supply five or nine pre-pick exposures each. Preserve the margin for jaw clearance, the hold decision, observed contact, requested turn, effort of 9.2 N in the simulated servo loop and original release as option zero. A held grasp has no options.
2. Alternative releases require supported handle-end estimates in both views, a correction of at most 40 mm and an estimated radius no larger than 12 mm. Include the uncorrected release if it is distinct and passes the added checks. Try a desired endpoint at nominal center and at ±12 mm on the two local axes. Move from option zero toward each request by fractions 1, 0.75, 0.5 and 0.25. Keep the first permitted result at least 3 mm from all earlier options. Cap the set at six. It is independent of the eventual marker.
3. Each **new** option must pass the original receiving footprint test at the original anchor and at both estimated bounds on the observed center. Use the union of measured background over the three hypotheses plus the earlier color-obstacle evidence. Maximum requested adjustment is 20 mm and maximum hand displacement relative to the nominal center is 39 mm. This finite screen assumes the region outside the visible source obstacles is unobstructed. It cannot establish continuous path clearance.
4. Simulate the frozen prior release once. If the arm never departs, charge that failure to every method and every requested marker. Otherwise simulate all alternate releases from the same initial scene with the same mass, friction, calibration and effort controller. Compare canonical bytes of the complete controller observation trace and slide feedback through departure. A different prefix aborts the comparison. A statically refused alternate remains a counted failure. It never contributes a fictitious path.
5. Use the [independent transfer witness](../../ros2_ws/src/rover_replay/rover_replay/manip_exchange.py) and the existing simulator. A verified transfer requires the chosen pixel on the synthetic handle, actual completion, a verified independent release and no unintended contact. Separately measure the final handle center in the horizontal plane. A 5 or 10 mm success additionally requires its distance to the requested marker within that radius. The radii are experimental objectives. Existing custody and simulated motor checks stay in force.

## Which measurements can enter the predictors?

| Input | Shape per start | Origin |
| --- | --- | --- |
| Geometry | 22 | Measured grip point, axis, anchor and tail differences, view and evidence summaries, selected turn |
| Paired crops | 2 × 4 × 16 × 48 | Measured height, depth coverage, intensity residual and chroma residual in a 4 mm grid along the handle |
| Lift history | 12 × 6 | Evenly spaced controller samples from close through departure, using slide gap and asymmetry, mean and differential servo effort, symmetric trim and relative time |
| Options | 6 × 4 plus mask | Release shift and predicted center from the two-view measurement, in the known rotated shaft frame |
| Goal | 2 | Requested position in that same horizontal frame |

The masked options depend only on the fixed proposals and whether the common lift reached departure. For each valid lift, include every option regardless of its later outcome. The input type has no scene index, class, visibility mask, physical mass, friction, true obstacle positions, measured load pose, drift, support force, bottom clearance, terminal coordinates or branch outcome. Motor effort is a simulated actuator quantity. It is distinct from the actual vertical contact force recorded for the evaluator.

## Models fixed for comparison

The release scale is 12 mm. Let `q` be a requested marker and `g` the geometric estimate associated with a release. Score squared distances in these normalized units with temperature `2 × (5 / 12)²`. Neural models predict verification, contact and loss logits plus a carry-drift value. Their ranking adds the log predicted probability of verification to the utility. These scores cannot admit a blocked action or override a failure.

| Method | How it ranks legal options |
| --- | --- |
| `first` | Always use the original [measured correction](../active_grasp/precise.py), independent of the marker |
| `geometry` | Minimize the distance between the requested point and the measured estimate |
| `ridge` | Add a fitted linear physical correction using the measured geometry, mean motor signals and release values, with ridge penalty 10 |
| `direct` | Predict the goal-conditioned utility residual over the geometric score. Learn a soft distribution of choices from the relative distances of verified options. There is no explicit future state at inference. |
| `latent` | Predict the future representation for each option and retrieve the closest embedded request with the event term |
| `residual` | Add a learned two-coordinate correction to the geometric estimate. Minimize the resulting physical distance with the event term |
| `blind` | Remove command and geometry-of-release inputs. The network sees identical inputs for all options. Ties go to the original release. |
| `no_image` | Omit the learned camera crop features from the latent model, retaining measured geometry |
| `no_history` | Omit the learned lift history from the latent model |
| `no_metric` | Use the moving-average target without the distance constraint |
| `distilled` | Compress the latent ensemble's score distributions and event outputs to 486 coefficients using the same inputs as ridge. Physical labels are excluded from the distillation loss. |

For the joint embedding, an online encoder maps two coordinates through 24 hidden units to eight features. Its target copy takes a 5% moving-average step after each update. A shared camera encoder pools the two crop representations using their mean and absolute difference. It combines them with geometry, actuator features and a candidate release to produce an action-conditioned vector `h`.

The predicted representation is `target(g) + future(h)`. On verified actions, train it to match the target encoding of the final simulated center. Also pull the online encoding toward the detached prediction with weight 0.25. To discourage collapse, fit distances between online encodings of achieved and randomly requested positions to the physical distances using a Huber loss weighted by 0.8. Report the average relative distance and effective covariance rank on a 9 × 9 grid, including the version without this constraint. An auxiliary coordinate probe sees a detached representation only. The latent choice uses encoded distances and does not consult that probe.

The three main policies each use three initializations beginning at 77394. Compare individual first members for the representation ablations. Use the same data order, 48 epochs, batches of at most 32 active starts, gradient norm limit 2 and AdamW with weight decay 0.002 and learning rate decaying from 0.003 to 0.0003. Each fit batch draws the center plus seven random markers uniformly in a disk of radius 13.8 mm. Only the fit partition supplies optimizer labels. Development logs do not select the final checkpoint. Report warm single-start ranking time separately from observation processing.

## Held-out design

| Partition | First seed | Starts | Appearances |
| --- | ---: | ---: | --- |
| Fit | 1283100000 | 384 | Clear and missing depth |
| Development | 1283101000 | 96 | Clear and missing depth |
| Matched | 1283102000 | 240 | Clear and missing depth |
| Appearance shift | 1283103000 | 192 | Gravel, dim, glare and steep |
| Non-targets | 1283104000 | 144 | All six, no motion |

Positive starts cycle through small, empty, thin, near, small, low, distant and tall obstacle cases. Appearances are crossed with that cycle. The four shifted settings are unseen by the new release optimizers. They may be familiar to the frozen perception readers. All partitions use the same bench and tool family. The separate 12-start pilots begin at 1283120000 with the same partition spacing. They exercise the pipeline and supply no reported evidence.

Each positive start receives 13 fixed requests in world coordinates. These are the center, six equally spaced points at a 6 mm radius, and six at a 12 mm radius rotated by 30 degrees. Each method can select one available option per request. Goals are additional questions about the same simulated trials. **The unit of resampling is a whole start.** Contrast success proportions by first averaging over that start's 13 requests, then taking 4,000 paired bootstrap replicates over starts. Report gains and regressions separately, including all perception holds, refused mechanical trials, grip losses and unintended contacts. Report non-target proposal counts separately. No real-world confidence claim or multiple-comparison correction is implied.

For each predictor with a coordinate output, also report the error on endpoint differences between all pairs of verified options at the same start. A cyclic permutation of commands relative to recorded outcomes tests sensitivity to their alignment. A separate intervention zeroes the actuator history. Score verification, contact and loss Brier errors, five-bin calibration gaps and measured drift where travel samples exist. Report the error of high and low ensemble disagreement quartiles. Neither disagreement nor an empirical calibration estimate is an operating margin.

### Does a correction depend on the action?

Use an additional diagnostic on starts with two or more verified alternatives. Let `eᵢ` be the endpoint prediction error vector for option i and `b` its mean over the verified options of the same lift. The mean squared error is exactly the sum of the common offset term `‖b‖²` and the action-dependent term `mean ‖eᵢ − b‖²`. The latter also determines the mean squared error on endpoint differences between pairs, after multiplication by `2n/(n − 1)` for n options. Compute those terms in mm² per lift and compare each coordinate predictor with geometry and ridge using the same whole-start paired bootstrap. A smaller common offset alone does not demonstrate better prediction of *changes* between release commands. The latent endpoint comes from its independent probe. The direct policy does not predict coordinates and cannot enter this diagnostic. No model is refitted or re-ranked here.

## Motion forecasts for replay

Freeze all policy parameters first. On the fit set alone, fit a ridge readout of corrections to a Cartesian rest-to-rest motion between the observed center and release estimate. Compare the analytic motion, a linear readout using the same features as `ridge`, and one augmented with the frozen latent ensemble's action features and predicted embeddings. The readouts cannot influence the selected action.

Sample 19 positions from departure through travel, arrival, lowering, release and verification. Parameterize the moving portions by fractional progress excluding the known 180 and 220 ms stationary dwells. Predicted samples use these phases, without access to the actual duration. Interpolate the measured load centers at those phases only during scoring. Report average 3D displacement error over verified action traces and paired contrasts resampling their starts. A path estimate assumes successful completion. It does not predict a collision-free trajectory, timing or an interrupted trajectory.
