# Offline science review

Use this workspace to inspect spectra, preserve which file belongs to which sample, prepare a debrief and test what public spectroscopy data can support. The app runs from a single local HTML file. It has no device connections, ROS services, uploads or automatic classifier for imported readings.

## Open the app

Open the supplied **Science.html** in a recent desktop browser. Alternatively build a small standalone copy from the repository root with Python 3.11. No network or Python packages are needed for this step.

```sh
python3 -B tools/science_review/build.py
```

Open `tools/science_review/build/index.html`. The default build includes the sample workspace, simulated rehearsal, published research notes and two soil regression summaries. For a file-only workspace use `--no-soil`. The optional public data build below adds the other studies. An offline copy can be moved without the repository. Explicit citation links open external sites when clicked.

## Use your own readings

1. Open **Samples**. The rehearsal has two simulated samples, two containers using slot 03 at different times, three heights on one sample and a missing intensity record on the other. Select an overlay to compare heights within a quantity. Drag a plot to zoom. Use the arrow keys to step through the primary readings.
2. Choose **New run** and give it a stable ID. Add a sample and site ID, then record the cuvette, handoff, slot, depth, evidence links, rationale and notes when known. A [site receipt](RECEIPT.md) can refer to a particular archived visit using matching run and site IDs. Retain the original archive.
3. Choose **Add reading** once for each trace. Use a [normalized two-column file with explicit units](TRACE_FORMAT.md). A different native export may need a separately documented conversion. Retain the unmodified instrument file as well. A commanded position never becomes a measured one automatically. Keep unknowns blank.
4. **Files** shows checksums and permits export of the exact imported text, correction of metadata, and removal of a mistaken link in memory. Keep earlier reviews if you need a correction history. **Save review** downloads the current project and its normalized files as JSON. Reopen the downloaded copy using **Open review** to verify it exactly. Alternatively check the file in Downloads and choose **I saved a copy**. A download request alone leaves the unsaved warning in place. Nothing is automatically stored in the browser. A replacement is checked before the current run is discarded.
5. Open **Debrief** for the site and sample record, first linked trace of each quantity, all file references, unresolved fields and team interpretation. Record the returned container separately, even when it refers to a tested sample. A missing handoff slot stays visible as an advisory. The printout includes source filenames and instrument settings. Print the review for a local backup. The example and all saved simulation reviews retain their origin label.

Files are limited to 4 MiB and 50,000 rows each. A review supports up to 48 samples and 100 readings per sample, bounded by 16 MiB of source data, 500,000 rows and 24 MiB of encoded JSON. Exact duplicate file content is rejected to flag accidental reuse. SHA-256 checks can detect inconsistent contents. They do not authenticate the operator, prove provenance or prevent someone from editing a packet and computing new hashes. Notes, instrument identifiers and visit references may be private. Save them outside source control.

## What the experiments establish

| Question | Test and result | Read more |
|---|---|---|
| Can we fit concentrations of a few known components? | A simple additive model scored 1.67% mean error relative to component scales on 30 measured combinations. It missed ten of 72 omitted-reference challenges on reused test rows. | [Absorbance study and data audit](absorbance_study/README.md) |
| Does the closest spectrum identify a material? | A shape matcher got 50/69 known visible specimens right before rejection. It accepted 11/41 outside specimens under its default rule. | [Minerals](mineral_study/README.md) · [New instrument](mineral_study/RELIABILITY.md) |
| Do pure references explain real mixtures? | On ten physical mixtures, removing related references reduced named-component recovery from 15/24 to 0/24. | [Mixture challenges](mixture_study/README.md) |
| Does soil prediction travel? | On 386 Swiss laboratory measurements, visible-band ridge error rose from 2.42 to 3.37 g/kg when whole fields were held out. | [Geographic transfer](soil_study/README.md) |
| Does added model complexity help? | Tuning on entire fields, nonlinear ridge reduced visible pooled error by 1.4% relative to linear ridge while raising the worst field error from 4.43 to 5.43 g/kg. | [Exploratory follow-up](soil_models/README.md) |
| What about an optical estimate of dissolved carbon? | On Finnish peatland water, single-band linear error was 6.66 mg/L for runoff and 18.46 mg/L for porewater. A nonlinear monotone fit scored 12.70 mg/L on porewater. The input units are cm⁻¹. | [Water comparison](water_study/README.md) |
| How much does UV help? | Partial least squares gave 1.58 mg/L RMSE on 24 later readings from a held-out brook. Three estimates were negative. In an exploratory visible-only comparison the error rose to 4.08 mg/L. The UV range view refits the model from 96 measured curves. | [Harvard Forest streams](stream_study/README.md) |
| Can an automatic quality alarm replace visual review? | A synthetic-only detector flagged 18.6% of unfamiliar clean curves. It is excluded from the sample workflow. | [Quality study](quality_study/README.md) |
| Does a better fit travel? | The [exploratory zero-intercept model](stream_followup/README.md) reduced RMSE from 1.58 to 0.60 mg/L on the 24 readings, with a loss on Nelson. In an [independent coastal test](stream_external/README.md) on 234 readings, a line at 254 nm did best overall at 0.67 mg/L. The candidate scored 0.79 and the original 0.81. Neither full-spectrum fit avoided negative values. |
| Do readers do better? | The [separate reader exercise](reader_study/README.md) scores initial estimates, decisions to withhold, and second looks with and without help. Each reader sees one set. No actual readers have been evaluated. |
| Where does the reference data live? | The optional [SQLite catalog](library/README.md) has 190 measured spectra, 58,830 values and separate query and training roles. The app lets you search and export a record with its labels. | [Schema](library/schema.sql) |

These are different optical measurements and different targets. The results are independent analyses of teaching or published data, except for the explicitly synthetic checks. No real CU measurements were used. A plausible spectral match does not establish unique molecular identity, general composition or life.

### Evaluate a defined target on team data

The [optional calibration tool](calibration/README.md) pairs review packets with independent laboratory results for **dissolved organic carbon in water**. This is a possible research target if the team has compatible data. The tool evaluates a training mean, predeclared single wavelength, ridge regression and two-component partial least squares on entire groups connected by site, run or session. It keeps one chosen reading per specimen, rejects simulations, checks for duplicate curves, keeps labels out of the optical features and writes an aggregate report. It does not deploy a model. Only synthetic tests have been run through this path.

Decide what quantity, units, type of material and error the team can defend before examining model scores. Verify the actual optical configuration and native export. Keep independent specimens, site and session IDs and separate lab values. Multiple heights do not increase the number of independent specimens. A model that only works on familiar sites should stay a research example.

## Build with the optional public data

Use a clean Python 3.11 environment and the pinned [requirements](requirements.txt). Get the exact source releases from the [mineral study](mineral_study/README.md), [absorbance study](absorbance_study/README.md), [water study](water_study/README.md) and [stream study](stream_study/README.md). Keep them outside the checkout. Set `USGS_SPLIB07A` to the USGS ZIP, `ROVER_HARVEY_WORKBOOK` to the original XLSX, `WATER` to the directory containing the two Finnish source files and `ROVER_STREAM_SOURCES` to the directory with the six HF459 CSVs. For an independent transfer check, set `ROVER_COASTAL_CSV` to the [BCO-DMO 3296 file](stream_external/README.md#reproduce). Choose an empty output directory `OUT` outside the repository. Run from the repository root.

```sh
python -m pip install -r tools/science_review/requirements.txt
s=tools/science_review
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export USGS_SPLIB07A ROVER_HARVEY_WORKBOOK ROVER_STREAM_SOURCES ROVER_COASTAL_CSV
export ROVER_STREAM_EXAMPLES="$OUT/streams.json"
export ROVER_STREAM_PREDICTIONS="$OUT/stream-predictions.csv"
export ROVER_MINERAL_EXAMPLES="$OUT/minerals.json"
export ROVER_HARVEY_EXAMPLES="$OUT/absorbance.json"
export ROVER_WATER_EXAMPLES="$OUT/water.json"
export ROVER_CATALOG="$OUT/reference.sqlite3"
python -B "$s/mineral_study/study.py" "$USGS_SPLIB07A" --verify "$s/mineral_study/metrics.json" --examples "$ROVER_MINERAL_EXAMPLES"
python -B "$s/absorbance_study/study.py" "$ROVER_HARVEY_WORKBOOK" --examples "$ROVER_HARVEY_EXAMPLES"
python -B "$s/water_study/water.py" "$WATER" --check --examples "$ROVER_WATER_EXAMPLES"
python -B -m tools.science_review.stream_study.study "$ROVER_STREAM_SOURCES" --check --examples "$ROVER_STREAM_EXAMPLES" --predictions "$ROVER_STREAM_PREDICTIONS"
python -B "$s/library/catalog.py" build "$ROVER_MINERAL_EXAMPLES" "$ROVER_HARVEY_WORKBOOK" "$ROVER_CATALOG"
python -B "$s/build.py" --minerals "$ROVER_MINERAL_EXAMPLES" --absorbance "$ROVER_HARVEY_EXAMPLES" --water "$ROVER_WATER_EXAMPLES" --catalog "$ROVER_CATALOG" --streams "$ROVER_STREAM_EXAMPLES" --coastal "$ROVER_COASTAL_CSV"
```

Reproduce the follow-up checks, generate the two reader forms and build the separate score page with the same environment. The optional **Coastal test** view requires the unchanged CSV and `--streams`. Omit `--coastal` to keep just the summary in **UV range**. In the full build, start on `sample-090` to see two impossible predictions. Change surveys to see the rankings reverse. The app checks all three fits against the archived survey results before displaying a reading.

```sh
python -B -W error -m tools.science_review.stream_followup.study "$ROVER_STREAM_SOURCES" --check
python -B -W error -m tools.science_review.stream_external.study "$ROVER_STREAM_SOURCES" "$ROVER_COASTAL_CSV" --check --predictions "$OUT/external-predictions.csv"
python -B "$s/reader_study/build.py" "$ROVER_STREAM_EXAMPLES" "$ROVER_STREAM_PREDICTIONS" "$s/build/reader"
```

Only pass local, trusted study exports to the builder. Optional study exports include reference answers and training data. Keep them separate from field input. The application checks pinned observations and discrete decisions and embeds frozen teaching models. The browser recomputes mixture estimates and fits two-component partial least squares on the Harvard Forest study. Mineral decisions and held-out Finnish water points are replayed. The two soil comparisons use recorded aggregate scores. No generated database or raw measurement files are required for normal repository builds.

## Test

Use Node 22 or newer and Python 3.11. From a full repository, keep the study variables above for source-dependent checks. The optional archive receipt tests need the [replay environment](../offline/README.md) including the original ROS package sources. [Browser tests](tests/workflow.mjs) use the launcher and installed npm dependencies in [drive_review](../drive_review/README.md), plus a local Chrome or Chromium executable. Set `CHROME_PATH` if necessary. The browser runs offline against the full public build.

```sh
python -B -W error -m pytest -q -p no:cacheprovider tools/science_review
node --test tools/science_review/tests/*.test.cjs
node tools/science_review/tests/workflow.mjs
node tools/science_review/tests/preview.mjs
node tools/science_review/tests/performance.mjs
node tools/science_review/tests/sample_workflow.mjs
node tools/science_review/tests/sample_edits.mjs
node tools/science_review/tests/plot_performance.mjs
node tools/science_review/tests/reader_workflow.mjs
```

To exercise the two smaller builds as well, generate them with `--out tools/science_review/build/base.html` and `--no-soil --out tools/science_review/build/empty.html`, then set `CHECK_SMALL_BUILDS=1` for the preview command.

For before-and-after timings, put the older app in `tools/science_review/build/review-before.html` and append `review-before.html index.html` to both the performance and sample edit commands. Each run checks that both builds produce the same checksum on the same 500,000 synthetic rows. Reopening verifies a newly parsed file every time. Saving an already verified project is timed separately from serializing fresh input. These are local browser times without disk writes or final screen painting. There is no hardware timing claim.

The chart test separately measures cursor and zoom interactions and checks the SVG geometry and original values before and after a resize. It accepts a directory with older `charts.js` and `plot_math.js` sources as an optional first argument.

The browser workflow checks a visit, file import, incorrect units and IDs, correction, overlays, byte-for-byte export, return record, save and recovery from altered data. Preview runs across three viewport sizes. Timing uses synthetic packets and labeled teaching examples. Missing public source files cause explicitly marked skips for the associated unit tests. Study READMEs document full regeneration of published-data results.

**Data terms.** Software is covered by the repository [license](../../LICENSE). Public source measurements and adapted datasets retain their own terms. The USGS subset and Harvard Forest streams are CC0 1.0, the Harvey teaching examples are CC BY-NC-SA 4.0, and the Swiss, Finnish and Gulf of Mexico data are CC BY 4.0. Retain the study-specific citations, transformation notes and licenses with any shared data. The full public-data build includes noncommercial teaching material.
