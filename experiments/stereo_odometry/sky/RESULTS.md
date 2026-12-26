# A separate heading measurement changed the horizontal result

[Design](PROTOCOL.md) · [Selection](SELECTION.md) · [Numerical control](CONTROL.md) · [Camera timing and scale](../trails/RESULTS.md)

On two newly reserved [Devon Island recordings](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) the selected absolute solar filter reduced both horizontal RMS and final horizontal error relative to vision and the older anchored sensor. **The primary horizontal rule passed.** The same filter made height worse on 05. A small persistent sensor bias erased the horizontal advantage on 11. Keep the estimator in recorded evaluation. These results require an independent direction measurement, a measured launch orientation and known mounting. No such sun sensor was confirmed on the CU rover.

Furgale, Carle, Enright and Barfoot, *The Devon Island Rover Navigation Dataset*, IJRR, 2012. These are measurements from a pushcart, with differential GPS for scoring. The released launch orientation is shared across methods, including vision. It incorporates the organizers' original survey and attitude calibration. After launch no GPS fix enters inference. Each estimator uses the same accepted stereo translations with the corresponding camera reader. No rescaling or alignment is applied at scoring.

## Connected prefixes only

All paths stop at the first camera gap above three seconds. Neither distance nor error across that gap is inferred. Both readers covered 1,150 of 2,730 total intervals on 05 (228.69 m to the gap) and 819 of 1,934 on 11 (165.70 m). These are two routes selected for uninterrupted launch coverage. A failure on a short prefix would not have the same opportunity to accumulate error.

All errors in metres except the last two columns. RMS is the square root of the average squared error over the prefix including launch. Peak and last refer to horizontal position. Bearing gives the median absolute horizontal angle difference over windows reaching 10 m of survey travel. Chord gives the median absolute 3D endpoint separation error in millimetres for the same travel threshold. The 1,101 windows on 05 and 770 on 11 overlap.

| Route | Reader | Angles | RMS | Last | Peak | Height RMS | Bearing ° | Chord mm |
|---|---|---|---:|---:|---:|---:|---:|---:|
|05|Reduced|Vision only|4.293|9.647|9.647|0.424|2.592|40.9|
|05|Reduced|Tilt|4.202|9.711|9.711|0.303|2.243|40.8|
|05|Reduced|Anchored|0.780|1.878|1.893|0.303|0.666|40.9|
|05|Reduced|Steady|0.443|0.847|0.853|1.360|0.137|41.1|
|05|Full|Vision only|4.048|9.521|9.521|1.169|2.464|49.7|
|05|Full|Tilt|3.864|9.315|9.315|0.196|2.065|49.4|
|05|Full|Anchored|0.727|1.751|1.766|0.196|0.653|48.9|
|05|Full|Steady|0.576|1.219|1.219|2.072|0.239|49.7|
|11|Reduced|Vision only|0.845|2.029|2.029|0.823|0.785|45.0|
|11|Reduced|Tilt|0.930|2.304|2.304|0.625|0.823|45.1|
|11|Reduced|Anchored|0.960|1.464|1.551|0.625|0.684|44.9|
|11|Reduced|Steady|0.309|0.204|0.437|0.216|0.290|45.1|
|11|Full|Vision only|1.232|2.938|2.938|1.319|1.073|54.5|
|11|Full|Tilt|1.315|3.258|3.258|0.416|1.121|54.5|
|11|Full|Anchored|0.798|1.117|1.265|0.416|0.507|54.7|
|11|Full|Steady|0.442|0.947|0.947|0.504|0.514|54.7|

The reduced path on 05 ends 0.830 m along and 0.169 m left of the true end relative to the start-to-end bearing. Its height error reaches +2.791 m. A much smaller bearing error can coexist with a badly estimated vertical trajectory. Gravity updates, their mounting and the relation between inclination and specific force need their own checks.

## Same camera, altered angle readings

Each cell gives **RMS / final horizontal error in metres** for the fixed Steady filter. The corruptions are injected into real sensor logs. Visibility is suppressed for the middle third of prefix time in the gap column. The persistent 3° offset begins a third of the way through. No original frame or time stamp changes.

| Route | Reader | Original | Gap | 30° jumps | 3° bias | No sun | No angles |
|---|---|---:|---:|---:|---:|---:|---:|
|05|Reduced|0.443 / 0.847|0.986 / 1.602|0.462 / 0.875|2.184 / 5.386|4.265 / 9.713|4.293 / 9.647|
|05|Full|0.576 / 1.219|0.843 / 1.268|0.546 / 1.145|2.391 / 5.919|3.948 / 9.372|4.048 / 9.521|
|11|Reduced|0.309 / 0.204|0.330 / 0.581|0.318 / 0.189|1.360 / 2.991|0.905 / 2.237|0.845 / 2.029|
|11|Full|0.442 / 0.947|0.806 / 1.659|0.440 / 0.951|0.784 / 1.853|1.289 / 3.164|1.232 / 2.938|

- Both clean readers used 300 solar and 344 tilt updates on 05, with one expired solar and four rejected tilt readings. The reduced reader downweighted 18 solar and 297 tilt readings. Full downweighted 22 and 304. Last accepted ages at the stop were 0.094 s solar and 0.203 s tilt.
- Both used 223 solar and 214 tilt updates on 11. Reduced downweighted 6 and 146. Full downweighted 6 and 162. Last accepted ages were 1.641 s solar and 0.344 s tilt.
- The solar gap removed 98 and 75 readings. The jump test rotated 42 and 31 readings using the most recent measured vertical in 25 and 13 cases and the nominal vertical in the remaining 17 and 18. Rejection counts were 41 and 31. For the small offset, 114 of 204 and 62 of 148 used the measured vertical. Neither route recorded a rejected solar outlier under the persistent offset. A smooth error may be consistent over time. Two sensors with the same mounting error can also agree.
- With all directions withheld, the maximum effect of recomputing a relative rotation was below 0.000001 m. The [diagnostic change](CONTROL.md) preserved all 24 original traces byte for byte.

## Repeat

Follow the [reader build](../../../tools/rover_lab/trails_review.md#check-the-build) and [development recording instructions](../trails/RESULTS.md#run-it-again). Keep `T/obs` from that run and also put the original `grey-rectified-512x384-s05.zip` and `grey-rectified-512x384-s11.zip` in `RAW`. The [identities](archives.json) are checked before processing. Use a fresh `S`. Exact digests below reflect one numerical build. Preserve differences if using another platform.

```bash
set -e
: "${RAW:?original archives}" "${T:?earlier camera run}"
S="$(mktemp -d)"
sky=stereo_odometry.sky
key=c8c439270201cbaa45afbefe2df64b95f627b65fe202febc5d52fc74d30c04c1
archives=experiments/stereo_odometry/sky/archives.json
for check in "" --verify
do
    python -m "$sky.study" select "$RAW" "$T/obs" "$S/study" $check
done
for check in "" --verify
do
    python -m "$sky.study" collect "$RAW" "$S/observations" "$S/study" \
        --archives "$archives" --expected "$key" $check
done
for check in "" --verify
do
    python -m "$sky.study" test "$RAW" "$S/observations" "$S/study" \
        --archives "$archives" --expected "$key" $check
done
```

Comparison SHA-256 `af2d8e018238a5ffb487fe7f4796a423242117f13db493116c6fcfa2bc4bf61f`. The seven development and diagnostic sections matched [the first selection](SELECTION.md) in all fields except the recorded source digest for the revised check.

## Inspect the failure on the same scale

After both passes, build a self-contained error chart locally. It retains one error per interval to the nearest millimetre. The table uses the full precision values. No original camera data, coordinates or rotation logs are embedded. Choose route 11 with the 3° offset to see the estimate move farther from the survey than vision alone. The dashed green curve preserves the unmodified sensor run. Scrub over the chart or step with the arrow keys. **Restore inputs** keeps the same exposure selected.

```bash
for check in "" --verify
do
    python -m stereo_odometry.sky.profile "$RAW" "$S/study" "$S/Observed.html" $check
done
# Optional browser regression after installing the drive review dependencies
node experiments/stereo_odometry/sky/check.mjs "$S/Observed.html"
```
