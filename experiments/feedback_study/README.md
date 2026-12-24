# Feedback from a local observer

[Protocol](PROTOCOL.md) · [Observer comparison](../wheel_localization/README.md) · [Rate record format](../../tools/rover_lab/rates.md) · [Reference search](../corridor_study/README.md)

Run the same six-wheel course with multiple observations supplied to the tracker. Each run has its own simulator, measurement history, future commands and resulting contact trace. The departure plan and initial pose are common within a controller family. The trial generator alone sees the unobserved rate channels and mechanical truth.

## What changes

* `rolling` uses the learned five-exposure contour, the [rolling hybrid model](../response_study/README.md) and damped least squares. All variants still consume six wheel measurements during the stationary check and action forecast. Even a no-encoder **position observer** here leaves those other dependencies intact.
* `simple` computes a geometric detour from a single stereo image. It uses the time-dependent reference and the estimated pose in a lead-and-feedback controller. No wheel history reaches the departure survey or that controller. A no-encoder observer in this family removes the encoder requirement entirely.
* `fix` is a simulated pose service with a new small perturbation of the actual position and heading every 200 ms. All other arms start at the first perturbed point, then use only synchronized rates and requests. `queue` uses a nominal command response. `commands` uses the learned correction with requests and horizontal gyro only. `rear`, `four` and `mixed` use the same correction with different measured wheel layouts. `average` and `median` use all six measured wheels and no neural correction.
* Keep a 100-sample stationary reference, one separate boundary reading and the actual observations every 20 ms. `rate_stream.Stream` checks every input, including sensor identity and clock. A block is complete only after its last endpoint. Rotate the result into the map using the initial measured heading. No wall-clock latency, queue loss or trigger error is simulated here.

## Reproduce

Use the [fixed-goal setup](../corridor_study/README.md) and the [mixed wheel model](../wheel_localization/README.md). Set `r` to a folder containing the four earlier model directories and `wheel-net`. The installed profile for the mixed reader must agree with that model. Use the same OpenCV, NumPy, MuJoCo and native projection and sweep builds. Keep BLAS single threaded.

```sh
parts="test lag higher combined changed"
for family in rolling simple
do
  python -m feedback_study.archive "$r/mobility/adaptive" "$r/wheels" "$r/response-models" "$r/hazards-models" "$r/feedback" "$family" $parts
done
python -m feedback_study.score "$r/feedback" "$r/wheel-net" "$r/feedback-results.json"
python -m pytest -q experiments/feedback_study
```

Append `--verify` to each command that generates or scores a recording. For a small check use a separate folder, add `--seed 230499 --count 4 --chunk 2` to the two archive commands and `--pilot` to the scorer. Distinct controller families and course types can run concurrently. A repeated command resumes complete groups. Full verification re-simulates the measurements and requires matching bytes for the archive.

## What a result establishes

The archive contains all applied commands and the vehicle motion and impact evidence. An independent log of completed blocks retains even the wheels hidden from a given observer. The scorer reconstructs the measured decision poses from the permitted subset and the original calibration. It checks the supplied decisions including the missing tail after a hold. Changing omitted channels and removing later pose fixes must leave the no-encoder decisions unchanged.

The scorer also rebuilds the route, control limits, hold and timing criteria and all contact-free arrivals from the mechanical evidence. It counts non-tire impacts at 2 ms, including hits between controller ticks. The simulation latch can miss them. There is no mechanism for a receipt or a high score to command a physical drive.

## Isolate a contact

Run `python -m feedback_study.failures` to replay nine action logs with the [fine-step recorder](../stop_replay/recorder.py). Only the simulation libraries and source tree are needed. The fixture retains changes at 20 ms boundaries, including interruptions partway through a request. Rebuilding a case uses the seed and the actual requests. No observer, optimizer or real hardware is involved.

With full records, `python -m feedback_study.failures --source "$r/feedback"` additionally requires byte agreement on extraction and exact equality of command, pose and force arrays. `python -m feedback_study.diagnose "$r/feedback" "$r/feedback-diagnose.json"` runs the secondary overrun audit. Its analysis of arrivals excludes holds and impacts to separate run-on during a clear departure from a truncated drive. Keep the denominators on the [primary scores](RESULTS.md).
