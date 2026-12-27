# CU Rover software review

[Recent measured comparisons, simulation results and short replays](EVIDENCE.md)

Start with [the laptop checks](tools/offline/README.md). The short run exercises replay and recorded perception. The full run adds native code, learned model tests and physics fixtures. [The station rehearsal](tools/rover_lab/README.md#rehearse-the-offline-stations) creates mission-specific records that can be checked after the process exits.

**Keep the physical drive and arm disconnected from these experiments.** The host timing study lost its command deadline under load. Mechanical studies still show collisions and grip losses. No test here qualifies a rover for operation.

## Where to work

| Goal | Start here | What to check |
|---|---|---|
| Understand the shared data model | [Replay](ros2_ws/src/rover_replay/README.md) and [ROS interfaces](ros2_ws/src/rover_interfaces) | Append-only event order, units, observation age, frame, authority and independently measured outcomes |
| Import camera and motion evidence | [Bag import](tools/rover_lab/sensor_bag.md), [mount setup](tools/rover_lab/camera_setup.md), [rates](tools/rover_lab/rates.md) | Retain missing data. Distinguish exposure, request, acceptance, application and motion |
| Review a goal approach | [Post observations](tools/rover_lab/README.md), [survey checks](tools/rover_lab/survey.md), [approach results](experiments/post_approach/RESULTS.md) | Confirm scale, timing, identity, stop distance and the whole footprint |
| Identify motion | [Real vehicle data](experiments/rover_world/RESULTS.md), [surface changes](experiments/field_response/RESULTS.md), [simulation](experiments/rover_dynamics/RESULTS.md) | Compare a fitted response and a learned one on matching histories and commands |
| Investigate a stall | [Stereo motion](tools/rover_lab/visual.md), [motion forecast](tools/rover_lab/forecast.md), [low progress](tools/rover_lab/low_progress.md) | Estimate past displacement first. Score prediction errors separately and retain losses during image gaps |
| Plan around an obstacle | [One-image departure](experiments/single_survey/README.md), [five-image map](experiments/hazard_map/RESULTS.md), [route comparison](experiments/corridor_study/RESULTS.md) | Never treat predicted extent as measured coverage. Check contacts along the executed path |
| Predict seven drives | [Runnable example](experiments/action_latents/README.md), [held results](experiments/action_latents/RESULTS.md), [training and compute](experiments/action_latents/REFERENCES.md) | Restore exactly one state before each alternative. Separate support, contact, holds and arrival. Keep generated imagery labeled |
| Inspect a full placement | [Planning through confirmation](experiments/arm_pipeline/README.md), [post-release reads](experiments/sightlines/RESULTS.md) | Include declined attempts and repeat the verification with a displaced reference |
| Review a controller | [Seven controllers](experiments/camera_tracking/RESULTS.md), [native cost](tools/response_native/RESULTS.md), [3D replay](tools/drive_review/README.md) | Review a common strike and an impact between samples. Keep refused runs in the denominator |
| Inspect a physical boundary | [Command lifetime](tools/lease_v3/README.md), [handoff measurements](tools/lease_v3/CADENCE.md), [stop replay](experiments/stop_replay/RESULTS.md) | Confirm vetoes survive delays. A local software acknowledgement cannot establish a physical stop |
| Choose a grasp | [Candidate sites](experiments/grip_search/RESULTS.md), [near-surface vetoes](experiments/near_surface/RESULTS.md), [alternative grips](experiments/near_surface/SITES.md) | Separate detection, pickup, carried load, landing, release and independent evidence |
| Review sample spectra | [Offline science review](tools/science_review/README.md), [reference database](tools/science_review/library/README.md), [validation with team data](tools/science_review/calibration/README.md) | Keep samples distinct from slots. Compare models on whole held-out sites and sessions. Preserve unlabeled measurements and missing files. |
| Preserve an instrument record | [Inert sites](ros2_ws/src/rover_replay/README.md#inert-landscape-records), [site ledger](ros2_ws/src/rover_replay/rover_replay/site) | Reopen originals, calibration, missing readings and uncertainty. Keep each capture with its own site |

## Follow a request through the system

```mermaid
flowchart LR
  file["Recording or simulated sensor"] --> time["Clock, frame and calibration checks"]
  time --> estimate["Perception and state estimate"]
  estimate --> intent["Mission or planner proposal"]
  intent --> permit["Authority, freshness and vetoes"]
  permit --> plant["Simulated device and mechanics"]
  plant --> file
  file --> log["Independent evidence"]
  intent --> log
  permit --> log
  plant --> log
  log --> audit["Replay and task score"]
  truth["Held reference and contact samples"] --> audit
```

The diagram describes the review boundary. Each study states which paths it exercises. For example, the simulated camera controller does not model the full command link. Timeouts, clock uncertainty, physics, label provenance and the operator interface require their own evidence. Results from separate experiments cannot be added together to claim an integrated mission.

## Review order

1. Establish the actual installed software, wiring, processor, camera calibration, feedback sources, legal task settings and owners. Treat every fixture dimension and every unmeasured limit as provisional.
2. Check interfaces and command expiry on recorded inputs. Reproduce the issue against the installed revision before proposing a port. Hardware inhibition, restart and braking require the responsible operators and independent measurement.
3. Review perception against synchronized observations, including missing, stale and misaligned examples. Keep a separate physical measurement for scoring. Add new test sites after using old failures to select a change.
4. Use an experiment only when the target task improves and costs, refusals and introduced failures are understood. Keep conventional controls as comparators. Freeze inference and validation together, including the selected sensors and supported image profile.
5. Review each subsystem independently before considering integration. Do not carry research artifacts, raw private recordings, training environments or model caches into a field image by default.
