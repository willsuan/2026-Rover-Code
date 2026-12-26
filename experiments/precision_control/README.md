# Does better motion estimation improve steering?

[Fixed controller comparison](PROTOCOL.md) · [Velocity follow-up](VELOCITY.md) · [Scoring and example selection](REVIEW.md) · [Frozen pose model](../precision_motion/SELECTION.md)

**[Position results](RESULTS.md)** · [Position review](evidence/review.html) · **[Velocity results](velocity/RESULTS.md)** · [Velocity review](velocity/evidence/review.html)

**Simulation decision.** Keep the existing 10 Hz Incumbent as the comparison controller. Better position estimates helped with the same velocity input. On separate roads, correcting velocity increased arrivals against the uncorrected control but introduced new strikes. The [separate outage experiment](hybrid/README.md) has a development screen and a registered design. Its new closed-loop evaluation has not been run.

Both experiments are disconnected computer simulations. Each policy starts with the same requested path, simulated parked disparity, measured origin, mechanical fixture and noise sequence. Its own requests then change its simulated motion, gyro readings and stereo imagery. A route refused before departure remains in the denominator. The controller receives no wheel readings or subsequent position fixes. An independent contact or tilt latch can inhibit a request. Physical motion, including any continued motion after inhibition, is scored separately.

There is no hardware transport, route authority, calibration procedure or timing guarantee. The simulated wheel servo still has internal state. The scene is static and the mount, suspension, control response and tire interactions are provisional. Blind motion after an available parked survey is a stress diagnostic. A real loss of vision would need an independently validated response.

## What changes

| Experiment | New input to the same controller | Main comparison |
| --- | --- | --- |
| [Position](reader.py) | A frozen 5 Hz stereo position stream with 100 ms intermediate estimates | Precision and Targeted share a separate command-and-gyro velocity estimator. Two native controls retain their own optical velocities |
| [Velocity](velocity/correction.py) | A bounded correction to the latest two completed body velocities using fresh near-edge measurements | Weighted and Precision have the same position filter and camera schedule. Direct tests whether a simpler optical correction works better |

The controller estimates delayed response from the preceding two seconds, tests candidate plans over the next two seconds and adopts only the first 200 ms. The last decision is at 7.0 s. Requests go to zero at 7.2 s and the physical score closes at 8.2 s. A hold can interrupt a request at any 20 ms tick. Every 2 ms physical solve and each extra tick endpoint contributes to the independent contact check.

The [100 ms reader](../precision_motion/online.py) supports 100 intervals. The pose fit covered 50. These two studies run 82 without a reset and report error at both 5.0 s and 8.2 s. The camera surface history retains at most five accepted estimates, discards estimates older than 40 slots and checks the age of the most recent estimate against 12 slots. The direct keyframe history is also bounded at 12 slots. The previously tested uncertainty radius never controls a request. In the glare panel the moving saturation stress covers only the first 5 s.

## Inspect the published comparisons

The compact evidence can be checked without a renderer. Use the repository root, a Python environment with NumPy 1.26.4, and the original sources. These checks only read local files.

```bash
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
python -m precision_control.ledger
python -m precision_control.boundaries position
python -m precision_control.velocity.ledger
python -m precision_control.boundaries velocity
p=experiments/precision_control
python -m precision_control.interventions "$p/evidence" "$p/evidence" --verify
python -m precision_control.returns "$p/evidence" "$p/evidence" --verify
python -m precision_control.interventions "$p/velocity/evidence" "$p/velocity/evidence" --velocity --verify
python -m precision_control.returns "$p/velocity/evidence" "$p/velocity/evidence" --velocity --verify
python -m precision_control.blind "$p/evidence" --verify
python -m precision_control.missed "$p/evidence" --verify
python -m precision_control.hybrid.screen "$p/hybrid/evidence" --primary "$p/evidence" --verify
```

The two ledgers independently check every row's position in the design, timing, label criteria, refusal and contact consistency. They recreate the paired bootstrap comparisons, disagreement IDs and decision from the CSV files. The score includes all supplied requests. Drift, terminal error and request variation are summarized over all **departures**, including later holds and strikes. Repeated optical interventions share base roads. Only the separately drawn combined blocks in the velocity follow-up are pooled.

The interactive `review.html` files open locally. Scrub at 100 ms increments or use the 5 s and finish controls. The maps share a scale and axes within each pair. The final label stays visible while reviewing earlier evidence. The two branches can have different poses and image content at the same time. The [selection rule](REVIEW.md) includes losses. An example never estimates a success rate.

## Reproduce the physical runs

Use the [isolated laptop environment](../../tools/offline/README.md). The original measurement environment used CPython 3.11, NumPy 1.26.4, OpenCV 4.11.0, MuJoCo 3.3.7 and the three native extensions below. The motion profiles are checked into the repository. Regenerating the controller studies needs neither a training pool nor a GPU. Use Bash, set `run` to a fresh output directory and build from the repository root.

```bash
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception:$PWD/tools:$PWD/tools/rover_lab"
mkdir -p "${run:?set a new output directory}"
for target in stereo_preview corridor_sweep ground_alignment
do
  b="$run/build/$target"
  cmake -S "tools/$target" -B "$b" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
  cmake --build "$b" --config Release
  ctest --test-dir "$b" -C Release --output-on-failure
  export PYTHONPATH="$b:$b/Release:$PYTHONPATH"
done
python -c 'import _ground_alignment, _stereo_preview, _corridor_sweep'
python -m pytest -q experiments/precision_control
```

Keep output roots separate. The following commands perform two independent physical runs and rebuild the summaries twice. For an initial wiring check use a different root and add `--pilot` to each invocation. A pilot has two cases per panel and cannot pass. With no discordant cases in a small velocity pilot, there may be no registered example to show.

```bash
for study in precision_control precision_control.velocity
do
  dest="$run/$study"
  python -m "$study.archive" "$dest/data"
  python -m "$study.archive" "$dest/data" --verify
  python -m "$study.score" "$dest/data" "$dest/results"
  python -m "$study.score" "$dest/data" "$dest/results" --verify
done

for mode in position velocity
do
  study=precision_control
  flags=()
  if [ "$mode" = velocity ]
  then
    study=precision_control.velocity
    flags=(--velocity)
  fi
  dest="$run/$study"
  python -m precision_control.review "$dest/data" "$dest/results" "$dest/review" --full "${flags[@]}"
  python -m precision_control.review "$dest/data" "$dest/results" "$dest/review" --full "${flags[@]}" --verify
  python -m precision_control.interventions "$dest/results" "$dest/checks" --archive "$dest/data" "${flags[@]}"
  python -m precision_control.interventions "$dest/results" "$dest/checks" --archive "$dest/data" "${flags[@]}" --verify
  python -m precision_control.returns "$dest/results" "$dest/checks" --archive "$dest/data" "${flags[@]}"
  python -m precision_control.returns "$dest/results" "$dest/checks" --archive "$dest/data" "${flags[@]}" --verify
done
```

An interrupted archive resumes complete groups. `--verify` regenerates all groups in place and requires identical bytes, including hashes of stereo inputs, plans, mechanical trajectories and solver forces. The code, numerical releases, native binaries, protocol and library versions contribute to the archive identity. Different native builds may change the hashes. A repeat tests determinism of that build. The public CSV check alone cannot establish the origin of a simulated measurement.

The [measurement audit](audit.py) regenerates the parked survey, checks that deliveries obey the assigned clock, reconstructs the velocity inputs and headings, rebuilds every plan from completed prefixes and verifies the exact requests through inhibition and coast. The [follow-up audit](velocity/score.py) also checks correction eligibility, stale observations and the measured displacement reconstructed independently by each velocity pair. The [terminal scorer](../corridor_study/score.py) verifies end conditions and all contact events without consulting predicted positions.

A separate post hoc [blind comparison](blind.py) reconstructs the two numerical integration orders using the same command and gyro model. Run it on the completed position study. Each CSV row records the first different issued request in milliseconds, maximum horizontal estimate difference in metres through that instant, maximum simulated center separation in metres over the whole drive and whether arrival and strike labels agree. An empty change time means identical requests. Omitting `--archive` checks the compact evidence only.

```bash
python -m precision_control.blind "$run/precision_control/results" --archive "$run/precision_control/data"
python -m precision_control.blind "$run/precision_control/results" --archive "$run/precision_control/data" --verify
python -m precision_control.missed "$run/precision_control/results" --archive "$run/precision_control/data"
python -m precision_control.missed "$run/precision_control/results" --archive "$run/precision_control/data" --verify
```

The [additional contact display](missed.py) includes every interval exceeding 1 N on drives where the sampling check missed all contacts. Each row of `missed.csv` gives a 20 ms start time and eleven normal force readings in newtons. The first ten are [substep solves](../contact_study/instrumented.py) at offsets from 0 through 18 ms. The final column records the additional solve at the 20 ms endpoint. They are simulator diagnostics.

The [terminal breakdown](BOUNDARIES.md) separates distance-only misses from contact, settling, heading and earlier failures. It also counts how often a paired difference survives every distance threshold from 60 to 100 mm while leaving the original 80 mm decision unchanged.

The [camera return analysis](RETURNS.md) checks how soon support returns, how much motion error remains and whether the loss overlaps the final two seconds of planned movement. The [supplementary image check](INTERVENTIONS.md) compares each policy with itself on the same road when only the motion imagery changes. It confirms that physical state cannot diverge before commands change, and that commands cannot diverge before the first altered exposure can reach a plan. Omitting `--archive` checks the event CSV and recreates the summaries without reconstructing sensor and force histories.

## Data dictionary

Both `outcomes.csv` files use one row per panel, zero-based index and policy. Binary fields use 0 and 1. Continuous fields use six decimal places or fewer, with additional digits only to preserve threshold decisions or a paired velocity diagnostic. The JSON reports contain the archive manifest identifiers, aggregate counts, distributions and paired differences. A blank numerical field means the event or measurement did not exist.

| Columns | Meaning |
| --- | --- |
| `success`, `declined`, `rerouted`, `unsettled` | Verified arrival, preflight refusal, changed path and failure to settle. Failures may overlap |
| `reason`, `hold_ms` | Empty for no hold, zero time for a preflight refusal, positive time for a later latch |
| `first_ms`, `observed_ms`, `peak_n`, `geometry` | First non-tire solver force over 1 N, its first sampled detection if any, highest normal force in newtons and part at that peak for strikes |
| `calls`, `delivered`, `supported` | Plans, motion stereo pairs including launch, and supported updates excluding launch. See the [support definitions](REVIEW.md) |
| `end_m`, `end_yaw_rad`, `end_speed_mps`, `end_turn_radps` | Distance and absolute heading error at 8.2 s. Speed and absolute yaw rate are the maxima over the final ten samples |
| `variation_mps`, `tracking_m`, `track_5_m` | Total variation of the 100 ms side requests averaged across sides, mean path deviation at 20 ms and deviation at the 5 s timestamp |
| `pose_5_m`, `pose_8_2_m`, `mean_first_m`, `mean_later_m` | Horizontal drift in each trajectory's own startup frame at 5.0 and 8.2 s and averaged over intervals 1–50 and 51–82 |
| `map_decisions_m`, `map_end_m` | Map position error with the initial noisy fix retained, averaged at active steering decisions and measured at 8.2 s |
| `before_mps`, `after_mps` | Follow-up mean absolute forward-speed error against withheld simulated motion, before and after the correction on the same drive. Empty for controls and if no completed pair reached a later plan |
| `status` | Follow-up only. One character at each of 35 possible corrections from 200 through 7,000 ms. Blank on the three unmodified controls |

The status alphabet uses `M` for a missing pair, `N` for no anchor, `S` for a stale edge, `I` for an invalid match, `W` for weak support, `A` for accepted, `C` for capped, `H` for inhibited and `D` for declined. Older corrected intervals retain their own timestamps in the 2 s response fit. A missing measurement never inherits the previous correction. The age histogram excludes inhibited and declined windows and groups missing history under `none`.

## Export for visualization

The full review exports `tracks.json` and a file per selected case. In `tracks.json` every run carries 83 planar samples from 0 to 8,200 ms in the fixture world. Each row gives X and Y in metres and heading in radians. Positive X is forward at nominal launch and positive Y is left. `received` and `support` are aligned bit strings. Their first position corresponds to launch. Follow-up feedback rows are stamped when both velocity intervals are complete.

Each case also has [drive review](../../tools/drive_review/README.md) body transforms. An independent recorder reruns the physical requests and must reproduce all poses, final twists, tilts and contact forces. `fixture.names` orders the bodies. Each of the 411 rows of `runs[].poses` contains a world translation in metres then quaternion X, Y, Z, W for each body. Rows are 20 ms apart. Contact timestamps come from the 2 ms solver. Tilt, terminal speed and contact times in these files describe the disconnected model only.
