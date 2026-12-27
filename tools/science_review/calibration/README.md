# Can water absorbance predict an independent lab result?

This optional offline study evaluates one endpoint, **lab-reported dissolved organic carbon in water, in mg/L**. It compares existing measurements retrospectively. It has no deployment, device or viewer integration and saves no fitted model or individual predictions. The full packet workflow has only run with synthetic records. The [separate public comparison](../stream_study/README.md) uses the same numeric routines with 96 published stream spectra. There is no CU performance result.

## Use existing review packets

From this directory, use Python 3.9 or later with NumPy and a current Node.js release (tested with Python 3.9.6, NumPy 2.0.2 and Node 25.9). Keep the original saved review JSON files, labels and reports in a private directory outside the repository. Set `DATA` to that directory. The names below illustrate three independent runs. The helper refuses to overwrite files.

```sh
python3 -B evaluate.py template "$DATA/run-a.json" "$DATA/run-b.json" "$DATA/run-c.json" --out "$DATA/labels.csv"
```

The template uses the viewer's [packet verification](../project.js) and [trace parser](../traces.js). It lists candidate absorbance readings. Each physical specimen must contribute **one** reading. Decide on a repeat-selection rule before seeing outcomes, retain exactly one row per packet sample, and keep any other readings in the unchanged packet. Every sample needs a selected reading and independent label. Intensity and reflectance are ineligible.

[CSV header](labels-header.csv)

```csv
run,site,sample_id,scan_id,trace_sha256,specimen_id,session_id,lab_result_id,matrix,reference_type,doc_mg_l
```

- Leave the first five fields unchanged. They bind a result to the selected file bytes and packet identifiers.
- Supply globally consistent physical `specimen_id` and acquisition `session_id` values. Use one `site` ID across visits to the same place. Reusing local slot numbers as site IDs can create false links. Never rename a repeated specimen to make a split work.
- Supply a unique `lab_result_id` for the independent reference. The exact declarations are `water` and `independent_lab`. The last column accepts a finite, nonnegative numeric result in mg/L. An absent or censored result cannot be entered as zero. Equal numerical results from distinct specimens are allowed.
- Use short identifiers beginning with a letter or digit and containing only ASCII letters, digits, dots, underscores and dashes. Maximum length is 63. Comparisons for repeated identities and grouping ignore case.

Declare one exact measured wavelength in nm before looking at labels or scores. Set `BAND_NM` to that number. For example, `BAND_NM=254` tests a useful [external baseline](../stream_external/README.md) **only if every selected trace actually measures 254 nm**. There is no band search, interpolation or nearest-channel fallback. Keep OD separate from published absorption coefficients in m⁻¹.

```sh
python3 -B evaluate.py evaluate "$DATA/labels.csv" "$DATA/run-a.json" "$DATA/run-b.json" "$DATA/run-c.json" --band-nm "$BAND_NM" --out "$DATA/report.json"
```

## What a score means

1. The reader checks packet and reading checksums, rejects simulation packets and requires absorbance in OD on one identical grid with at least two channels. A selected trace cannot recur in another sample, even as an unselected, reformatted repeat. Avoid IDs that differ only by case within a run (samples) or sample (readings). The study accepts up to 256 labels and two million selected values.
   Selected readings need UTC capture times, distinct dark and reference IDs, one instrument and identical settings text. Optical positions must share both the recorded value and source. The error names conflicting run/sample/reading IDs. A command and a measurement at the same position cannot be pooled. When every position is unknown or every position is a command, the report includes an `optical_position` warning. Verify path length, instrument and setup separately. Matching entries alone cannot prove comparability.
2. A shared site, run **or** session joins two rows. Links are transitive. Every fold withholds an entire connected group. Three independent groups and four training specimens with varying reference values in every fold are minimum software checks. They confer no scientific adequacy. Repeated physical IDs and repeated lab result IDs are rejected.
3. Baselines use the training mean and a fitted line on the declared channel. The full-spectrum model uses a linear ridge kernel averaged over channels, with fixed penalty 1. Centering, scaling and removal of constant channels use training rows only. A constant selected band or fully constant grid falls back to the training mean, flagged in the group report.
4. Two-component partial least squares is a second full-spectrum comparison. It centers the original optical features, uses training response values to find up to two predictive directions, and records how many the fold supports. Exhausted rank retains the last fit. Zero components return the training mean.
5. The `water-doc-evaluation-2` report gives pooled and per-group MAE, RMSE, signed bias (estimate minus reference), worst absolute error and the count of physically impossible negative predictions. Negative values remain in the scores. Equal-group MAE gives a small site block the same weight as a large one. Separate counts show how many held-out readings fall outside the training range in the declared band and in laboratory DOC. No outlier is discarded. `grid_sha256` covers the full ordered wavelength axis in little-endian float64 nm. The report contains grouping IDs and file hashes and should stay private.

Checksums establish consistency of saved content. They cannot establish independent lab provenance, genuine acquisition, correct sample matching or reliable grouping. A user-origin packet can still contain copied or synthetic numbers. The CLI sees only the identifiers and declarations provided. Repeatedly choosing a band or model using these scores would turn the holdouts into development data. A claim about a new instrument or field population needs separate evidence.

Run `python3 -B -W error -m unittest -v test_calibration` for synthetic contract, leakage and numerical checks. Test-only fixtures exercise the user-origin path with invented arrays. They are deleted at the end of each test.

One local speed check used 256 synthetic packets of 7,812 channels each, one specimen per independent group. Evaluation including packet verification took about 7 seconds, down from 27 seconds with the earlier ridge calculation. Eight groups of 32 specimens took about 0.8 seconds. These are rough offline timings on an arm64 Mac with Python 3.11, single-threaded NumPy 1.26.4 and Node 25.9. They exclude packet generation and browser work.
