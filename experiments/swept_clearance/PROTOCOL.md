# Changing the route after a single stereo survey

## Question

On unseen synthetic roads, can a planner that checks all suspension shafts and tire footprints improve contact-free arrivals and reduce non-tire strikes? The previous [camera-return study](../visual_motion/reacquire/ARRIVALS.md) gained arrivals but increased strikes. Its two 256-road combined blocks (771941 and 771961) are now development data. They include two rear-right strikes and the large group of declined requests. We use those blocks to fit the residuals, refine the objective and inspect failures.

Freeze training, thresholds, policy code, primary metric and comparisons before generating any of the following courses. All simulations are disconnected. No comparison implies hardware readiness.

## Fixed evaluation panel

| Block | Camera trial condition | Seed | Requests | Policies |
| --- | --- | ---: | ---: | --- |
| A | combined | 983077 | 256 | Main three and three extra controls |
| B | combined | 983117 | 256 | Main three |
| C | combined | 983147 | 256 | Main three |
| D | combined | 983191 | 256 | Main three |
| Mechanical changes | changed | 983209 | 128 | Main three |
| Uninterrupted | test | 983251 | 128 | Main three |
| Stripes | bands | 983263 | 64 | Main three |
| Weak optics | soft | 983273 | 64 | Main three |

Use indices starting at zero with no skips. Pool all four combined blocks for 1,024 primary pairs. Keep the four additional condition rows separate. Do not expand or stop the test based on observed effects. Use only development seeds for pipeline tests. Regenerate every published case in a separate execution on the same build and verify identical records. The repeats do not increase the statistical sample.

## Comparisons

* **Prior** uses the tuned geometric contour, original route search and continuous optical motion observer. It receives no position offset on the returning image.
* **Selected** uses the same geometry with the earlier projection and learned camera-return weighting. This is the primary comparator.
* **Candidate** keeps the selected feedback and changes the initial route rule. It calibrates block extents and heights from the frozen stereo agreement network. It sweeps the nominal mechanism and a second path from a learned tracking residual. It can choose a different path or decline before departure.
* **Agreement** on block A feeds the original planner the earlier agreement network's selected binary contour. It uses the selected feedback.
* **Static** on block A removes the learned motion residual from the candidate. Both path evaluations use the nominal pose sequence.
* **Tips** on block A reduces each candidate suspension capsule to the sphere at its lower endpoint. It retains the tire footprints and both trajectory estimates.

Inputs are the requested path, measured starting pose and first rectified pair. The learned heads see no future observations during planning. Reuse the same scenes, noise streams, lost-frame indices, controller, endpoint, 72 motion intervals and 10 coast intervals across policies. The reserve changes with the geometric representation. Report it separately from the earlier point-to-cell reserve. Keep the measured support requirement at 48 percent. Predicted occupancy never adds observed rays. Only the simulator and scoring side see terrain truth, contact forces and true poses after model fitting.

## Endpoints and decision

Count every request. A declined start, a hold, a non-tire strike or a miss of any terminal criterion counts as a failed arrival. Use the existing independent [scorer](../corridor_study/score.py). A strike is any non-tire normal force over 1 N on the 2 ms records. At 8.2 seconds require at most 80 mm position and 0.08 rad heading error and at most 0.025 m/s planar speed and 0.04 rad/s yaw rate over the final ten sampled states. Position error summaries are conditional on departure.

Primary is candidate minus selected for contact-free arrival rate. Report gained and lost arrivals, added and removed strikes, departures, declined starts and unsettled endpoints. Use the shared paired percentile bootstrap with 4,000 resamples and seed 2731, paired by road. Also report the same contrasts against prior and the extra controls. Extra comparisons are descriptive. Report all new contacts and inspect representative successes and failures.

Recommend further simulation with the candidate as the reference only if the primary arrival interval is strictly above zero, the primary strike count is lower, and its total arrival and strike counts are at least as favorable as prior. A lower observed strike count does not bound real risk or establish a lower population strike rate. If the joint criterion fails, retain the earlier reference and describe the tradeoff.

Measure parked planning separately from simulation, with numerical libraries and OpenCV limited to one thread. Include the stereo front end, both detection and route ranking. Use paired inputs, warm up, and report median and 95th percentile with platform and scope. No communication, physical delays or onboard timing claims enter this simulation.
