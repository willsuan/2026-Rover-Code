# Does the frozen 5 Hz reader improve simulated steering?

This is a separate, disconnected controller study. The [pose test](../precision_motion/PROTOCOL.md) used fixed commands and 50 observation blocks. In this test a changed estimate changes the next simulated request, the mechanical trajectory and the subsequent camera and gyro history. No hardware or live commands are involved. Proceed beyond the pilot only after the earlier observer passes its independent accuracy and two-pass timing checks.

## Frozen design

Use the [camera tracking](../camera_tracking/PROTOCOL.md) simple departure survey and identified response controller. A stationary simulated disparity, initial measured pose and requested path produce one detour or refusal. Hold the reference, gains, command limits, two-second response history, forecast search and initial state fixed across observers. Fresh stereo is rendered from each branch's own physics, with common terrain, random seeds, optical parameters and noise draws. Equal schedules and states must give equal pixels. Never reuse a future sensor sample from another branch.

Apply a 20 ms request tick and a 2 ms physical solve. Accept a new plan every 200 ms using completed observation blocks only. After 7.2 s driving, request zero for a further 1 s. Each 100 ms block has five issued requests and six angular rate samples including the shared boundary. A perturbed up vector initializes attitude. There are no wheel rates, true poses, terrain labels, hidden motor parameters, subsequent absolute fixes or future camera observations in a decision. The simulated wheel servo has its own internal state. Preserve the existing independent 20 ms contact and tilt latch. It can inhibit requests but cannot steer. Count a strike even if the latch misses it.

| Policy | Position source | Velocity used in the fitted response |
| --- | --- | --- |
| Precision | Frozen stacked reader, epoch 30, launch and even slots | Commands and gyro |
| Targeted | Frozen low-progress dual observer at 10 Hz | Commands and gyro |
| Keyframe | Previous frozen 5 Hz dense reader | Commands and gyro |
| Local | Command and gyro integration alone | Commands and gyro |
| Targeted native | Same 10 Hz dual observer | Its own estimated body velocity |
| Incumbent | Earlier camera tracking stereo observer at 10 Hz | Its own estimated body velocity |

The first four arms share a separate frozen no-encoder velocity estimator applied to their own requests and gyro. This isolates the position change. The other two controls preserve the advantage of optical velocity. Do not differentiate any corrected pose. Use the [pinned position weights](../precision_motion/SELECTION.md) without refitting, changing intensity processing or substituting another candidate. The learned radius failed its earlier test. It has no role here.

## Fixed requests before generation

Use [camera tracking's generator](../camera_tracking/simulate.py), starting at index zero without skips. Primary combined includes the original eight consecutive missing exposures. The additional stress rows reuse combined indices and are paired diagnostics, not additional independent roads. Keep the departure survey fixed on all appearance changes. A mount change is applied to the rendering of the motion images only. Regenerate the initial survey on changed mechanical scenes.

| Block | Seed | Count | Intervention |
| --- | ---: | ---: | --- |
| combined | 872041 | 256 | Challenging geometry, lag, degraded survey and camera gap |
| ordinary | 872053 | 128 | Independent nominal test routes |
| restored | 872041 | 64 | Combined with the gap removed |
| bands | 872041 | 64 | Striped appearance |
| soft | 872041 | 64 | Weak optics |
| glare | 872041 | 64 | Original moving glare over the first 5 s, unchanged thereafter |
| blind | 872041 | 64 | No motion imagery, including the launch pair |
| changed | 872041 | 64 | Changed mass, grip and block geometry |
| raised | 872041 | 32 | Height +50 mm |
| lowered | 872041 | 32 | Height −35 mm |
| pitch | 872041 | 32 | Pitch +0.04 rad |

There are 864 requests across all conditions and 384 independent base indices. Simulate all six policies on every request. Each policy sees every scheduled pair that remains available. The Local policy never receives images. A declined start uses no moving observations and earns no arrival. Blind tests open-ended drift after an independent preflight. It gives no authority to continue without vision. Keep the original [glare method](../precision_motion/UNCERTAINTY.md) and do not invent pairs during outages. Use 872033 and 872037 for wiring tests only. No pilot contributes to a measured comparison. No optional stopping, sample expansion or threshold changes.

## Scoring and decision

Use the independent [terminal scorer](../corridor_study/score.py) with all requests retained. Arrival requires no decline or later hold, position error at most 80 mm, heading error at most 0.08 rad, planar speed at most 0.025 m/s and yaw speed at most 0.04 rad/s through the last ten 20 ms samples, and no non-tire normal force over 1 N at any solve. Report declines, holds, strikes including new and missed contacts, failure to settle, and arrivals. Report terminal distance and estimated position errors separately among departures, including strikes. Also report request variation.

Primary comparison is Precision minus Targeted in arrival rate on all 256 combined requests. Use a paired 95% percentile bootstrap over whole requests, 4,000 resamples with seed 2731. Record gains and losses and added and removed strikes. Apply the same comparisons to each remaining reference and each block separately as descriptive results. No pooled appearance comparison. Check that Local yields the same motions across paired appearance changes.

A positive result requires the lower primary bound to exceed zero, no extra combined strikes, and at least as many combined arrivals and no more strikes than Keyframe, Targeted native and Incumbent. Also require no fewer arrivals and no more strikes than Targeted and Incumbent on ordinary and each adverse panel. Retain the original controller for comparison on any failure. Any new individual incident remains a failure case requiring inspection, even if totals improve. A passing result motivates another simulation only.

Record position error versus the true simulated pose in the startup frame at 5.0 s, at 8.2 s and averaged separately over the first 50 and last 32 updates. Include both camera and intervening outputs. Report physical distance to the timed reference at 5 s separately. It is too early to award a terminal arrival then. The longer interval deliberately exceeds the training horizon. Do not restart or reset filter state at 5 s.

Repeat generation in independent processes with exact command, observation, pose and contact checks. Rebuild all planning calls from the recorded prefixes and recheck the physical labels. Retain every comparison and preserve selected wins and failures for offline replay. There is no simulated transport, scheduling or compute delay. A faster offline observer cannot establish a command deadline on a rover.
