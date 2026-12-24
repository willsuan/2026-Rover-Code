# Where the rover can verify a stop

The sighted region planner completed **290 of 320** combined requests. The map-based region planner completed **223 of 320**. The advantage came from verification. With the camera decision removed from scoring, the map-based planner actually met the mechanical and distance criteria **ten more times**. Both observations matter when planning the next test.

[Protocol with thresholds and commands](PROTOCOL.md) · [Camera study](CAMERA.md) · [Whole-trip audit](../../ros2_ws/src/rover_replay/PASSAGE.md)

## Matched courses

Every row includes declines. Entries are complete stops / physically qualifying stops. Completion requires a measured, associated post as well as the full simulated mechanical, clearance, motion and stability criteria. The synthetic post is a vertical axis with no collider. See the protocol for map and optical errors, sampling and validation assumptions.

| Policy | Ordinary, 256 | Higher, 256 | Combined, 320 | Offset stress, 256 |
| --- | ---: | ---: | ---: | ---: |
| Original endpoint | 100 / 251 | 75 / 197 | 94 / 233 | 36 / 168 |
| Map, axial | 181 / 254 | 145 / 198 | 175 / 242 | 45 / 182 |
| Map, region | 181 / 255 | 182 / 248 | 223 / 308 | 57 / 229 |
| Sighted, axial | 239 / 245 | 195 / 198 | 226 / 234 | 116 / 121 |
| **Sighted, region** | **242 / 248** | **241 / 245** | **290 / 298** | **172 / 180** |
| Sighted, reserve | 242 / 248 | 242 / 246 | 292 / 299 | 173 / 182 |

Under the combined challenge the prespecified sighted region policy gained 80 completions and lost 13 against map region. That is +20.94 percentage points (4,000 paired resamples, 95% interval +15.62 to +26.25). Against sighted axial alone, changing the set of possible approaches gained 64 and lost none (+20.00 points, +15.62 to +24.38). Searching earlier in reserve gained two over sighted region, with the 95% interval touching zero. These comparisons share cases.

| Sighted region vs map region | Gained | Lost | Change in percentage points | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Ordinary | 67 | 6 | +23.83 | +17.97 to +29.69 |
| Higher | 63 | 4 | +23.05 | +17.58 to +28.52 |
| Combined | 80 | 13 | +20.94 | +15.62 to +26.25 |
| Offset stress | 127 | 12 | +44.92 | +37.88 to +51.95 |

## What failed

| Combined | Declined | Held including declines | Struck | Outside 1 m at end | Chose new heading | Incorrect indication |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original endpoint | 80 | 83 | 4 | 86 | 0 | 0 |
| Map, axial | 72 | 74 | 4 | 77 | 0 | 0 |
| Map, region | 2 | 6 | 6 | 11 | 70 | 0 |
| Sighted, axial | 79 | 82 | 5 | 84 | 0 | 0 |
| Sighted, region | 9 | 12 | 6 | 19 | 70 | 1 |
| Sighted, reserve | 9 | 11 | 5 | 19 | 99 | 1 |

Failures can overlap. No combined arm violated the 0.40 m lower margin at a sampled configuration. On offset stress, seven map region runs did. In that condition sighted region registered no lower-margin violations and two terrain strikes, but declined 72 drives. The survey failed in 70 of those cases (41 coordinate disagreements, 27 missing markers, two scale disagreements). Two had no qualifying route. Only 186 of the 256 were measurable at departure. The survey's 95th-percentile position error on those accepted observations was 46.7 mm. The full nominal map distribution had a 452.8 mm 95th percentile. Rejection and measurement accuracy both count.

In combined conditions, 314 surveys passed. The map error's 95th percentile was 155.3 mm across all requests, the survey error's was 41.3 mm on accepted observations and the final reported axis error's was 17.0 mm on sighted region indications. Sighted region passed position, motion and distance without a valid completion eight times. Map region did so 85 times. Its terminal check refused 59 for an excessive upper distance bound and 21 for an insufficient lower bound across **all** combined requests. Tightening the geometry with known dimensions merits a separate test. Simply removing the uncertainty allowance could certify a bad stop.

### Same drive, different terminal check

On sighted region combined drives the original prism fit completed 280 and the narrow camera completed 145 compared with 290 for the primary check. All three still issued one incorrect indication after an earlier strike. The older rectangular clearance check completed 291 there. In the offset stress control on the original endpoint, it also indicated a stop that failed the actual distance test. On ordinary sighted region drives it made one incorrect indication. Retain the more conservative bound while evaluating better distance witnesses.

### A camera cannot establish the whole trip

Four incorrect primary indications occurred across the six arms and four conditions. Two occurred in the higher condition (map axial and map region) and two in combined (sighted region and reserve). All followed a terrain strike. A right rear suspension contact at 5.708 s in combined course 43 reached 96.95 N for **one recorded solver sample**. The next 20 ms endpoint missed it. The policy saw a valid-looking post at rest. We counted a failure.

A separate replay of [complete event receipts](../../ros2_ws/src/rover_replay/PASSAGE.md) withheld all four indications without losing any correct completion. The idealized event source uses the simulator's own strike evidence and full sample coverage. This verifies event propagation. No comparable physical event source has been established. There is no claim of avoiding impacts. Each arm can repeat an identical physical event. The four indications are not four independent incidents.

Scoring reconstructed the distances, routes, hold states, physical labels and associations for 6,528 simulated drives. The score and separate trip audit reproduced byte for byte. Report SHA-256 values are `32a558139ba006809f2dc5b86b6f4b2a9983cf8b2a1090b083cfd897da71ffd9` and `812e6dcda8a8c2e8c98bfff0672cd5220198e6d9e1fe4e812df3b9fe01d7e9ae`.

Full replay regenerated all 6,528 trajectories and the associated synthetic camera exposures, mechanical traces and observation decisions exactly on the original stack. The [clearance reanalysis](../clearance_study/RESULTS.md) keeps those drives fixed. A [separate comparison](../terminal_margin/PROTOCOL.md) checks changed aim points and a longer waiting interval on new cases.
