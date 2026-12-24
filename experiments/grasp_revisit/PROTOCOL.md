# Can better measurements recover clear grips without increasing contact?

[Previous sweep comparison](../grip_depth/README.md#solid-approach-obstructions) · [Stationary observation](policy.py) · [Independent contact scoring](trial.py)

## Origin

The 720-scene comparison starting at seed 41350000 is now development evidence. The dual-camera sweep with placement checks and effort feedback completed 472 valid transfers. It lost grip four times and declined 244. All four losses followed 31–32 mm rear offsets. Of 120 empty-table cases it declined 18, all with simulated missing and noisy depth. On some of those, all 16 pad subregions had low surface support but scattered high readings also vetoed the stroke. A longer static sequence resolved all 20 empty-table proposals with that appearance on the development set. It also proposed a new grip between two obstructions. That example changes its registered position across the observations. Keep an independent consistency check.

## Controls

* **Current** uses the original five frames per view, the two frozen neural classifiers, the original measured offsets and all original checks. It includes the receiving location and optional in-plane turn. The simulated jaw setpoint is 9.2 N per modeled slide with unchanged travel and rate limits. These are virtual quantities.
* **Fine** adds observed cross sections within the original 32 mm search. Prefer the original first three choices, additional forward offsets and then progressively larger rear offsets. Every point must pass registration, pad and bridge clearance, reciprocal depth, both surface classifiers, placement, kinematics, mechanical simulation and independent evidence checks.
* **Longer** repeats the original search on the first five plus four additional measured frames per view only if the original refusal was for clearance and at least 16% of the first ten depth images' pixels were missing. No retry on failed identity, registration, pose agreement, surface classification or landing. Compare calibrated positions before and after, and veto a cluster of four high readings within 6 mm of one another's central return in the initial pad region. The nine-frame result still needs all original measurements. An earlier high reading without local support cannot itself approve or veto a grip.
* **Adaptive** combines fine search and that same bounded retry, conditional on the fine search result.

Use the same 20 ms sample period and paired camera geometry throughout. Assess the first five images at virtual time 90 ms and all nine at 170 ms. This is a comparison of the evidence available at each time. Acquiring the extra frames adds 80 ms of sensor history. Compute, transfer time and robot motion remain separate. Always generate the full record for replay and validate the entire capture even if the first observation suffices.

## Predeclared comparisons

Primary evaluation uses 60 fresh seeds per combination of the six original solid layouts and six acquisition styles, 2,160 attempts. Compare **adaptive minus current** in the fraction delivered to the requested destination with no unintended collision, a measured visible contact pixel and a verified independent transfer witness. Count every refusal and loss. Report the paired 95% interval over scenes, plus gains, losses, rejected goals, accepted poses, initial and final contact violations, slips, peak effort and repeated observation cost. The two intermediate comparisons separate the mechanisms. Repeated controllers see the same sensors and dynamics. Equal plans reuse one deterministic mechanical trial.

Also test 48 fresh examples per style with thinner obstacles and 48 with lower obstacles. These are separate stress conditions outside the original size distribution. Classify 32 scenes per style for each of 12 alternate object labels, recording any selection before placement, including choices later vetoed. Give negative objects no simulated motion. No new interference with a modeled obstacle and no increased rate of wrong-tool choices are prerequisites for recommending a policy on a given distribution. Any false proposal or impact remains a specific failure to investigate.

No type of rejection releases a resource or triggers physical motion. The virtual experiments use stationary calibrated crops, rendered axial depths, a hypothetical gripper, simplified solids, a known receiving area and the previous compensation assumptions. The actual CU linkage, collision envelope, force measurements and instrumented transfer need their own evidence.
