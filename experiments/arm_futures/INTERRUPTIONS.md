# What happens when the same grasp changes after departure?

The template study observed no lost grips on 1,679 nominal simulated release branches. That leaves little evidence about the loss predictor. This separate diagnostic asks a narrower question. Can the independent mechanical checks stop a transfer if the material or the actuator changes *after* the policy has chosen a command?

Freeze the issued latent policy, candidate bank and all earlier measurements. Revisit the first 48 matched and first 48 appearance-shift starts from the [template study](PROTOCOL.md). Cycle through its 13 markers, beginning at marker 3 to match the first gain illustration. Count every original hold in each condition. Keep the first four starts per group from the separate template pilot for code checks only.

For every reached lift, select one latent-ranked option from the original pre-departure data. Compare its recorded nominal execution with two independent [simulator interventions](../../ros2_ws/src/rover_replay/rover_replay/manip/pick_trial.py).

- **Slip.** Immediately after the departure observation, the existing slip fault reduces the sliding friction coefficient of the simulated pads and handle to 0.008.
- **Stuck.** After the lowering phase, the existing actuator fault keeps the gripper closed during the opening command.

The policy sees no intervention indicator. Require the complete prefix of sampled controller observations and jaw feedback through departure to match byte for byte across all three executions. The chosen option and predictions must remain identical. The intervention timing is known to the evaluator alone. Compare completion, contacts, grip losses, other failures, holds, 5 mm hits and independent release verification separately for each condition. Record the Brier error of the frozen predicted event probabilities on completed decisions only. These interventions impose failures on purpose. They cannot estimate an actual fault frequency or calibrate deployment risk.

Export the first matching triple for which the nominal attempt verified and both altered attempts failed if one exists. The traces are captured by replaying each command with the [instrumented simulator](../active_grasp/demo.py) and checking the physical digest. The measured motion and conditional prediction use different time axes. The logged stopping time includes the simulator's sampling period and describes the time from intervention until the simulated transfer stops. Earliest possible detection remains unmeasured.
