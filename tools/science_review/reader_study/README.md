# Comparing human interpretation with a model

**No team scores have been collected.** The goal is to separate three questions. How accurate is a first estimate? Which results would a reader hold back? Does a suggestion help more than simply looking again?

## Run it offline

1. A coordinator keeps the app, briefing, data and `Score.html`. Give each new participant **only one** file, alternating `Reader-A.html` (16 cases) and `Reader-B.html` (8 cases). Anyone who has seen the app's UV results, labels, either form or the briefing should select **Practice**. Keep those sessions separate.
2. Open the assigned file locally in a modern desktop browser. Compare the unknown measurement against earlier labeled examples and enter a best estimate in mg/L. Select **Report** or **Hold**. Every estimate counts. Downloads contain completed responses only. To resume, use the same HTML file with the saved JSON.
3. Keep the first pass file. The coordinator opens it in `Score.html`. For an optional second pass, issue the session's suggestions file **before** revealing any scores. Return only that suggestions JSON to its reader. It contains estimates for half of each station's cases and no lab values.
4. The reader confirms the saved first pass or reloads it, opens the matching suggestions file and reconsiders each case. Both groups see their first response. The control group gets no model value. A resumed second pass needs the same suggestions file again.
5. Collect the final JSON. In `Score.html` open that response, reveal the scores and print locally. Keep one final record per session. For a first pass alone the first saved completed file suffices. Never substitute a later practice attempt. The pages save nothing automatically. Keep downloaded responses, suggestions and printouts outside version control.

### Compare multiple sessions

Select several response files together in **Open responses** (up to 250 files per selection). A single session receives its own results screen when opened alone. Group scoring separates sets A and B and first exposures from practice. Each first pass must be complete. A first-only file can contribute a first score even if no second pass was taken. A partial second pass contributes no advice score.

The coordinator counts a session ID once. Among matching copies it keeps the longest second pass. If first answers, assignments or overlapping second answers disagree, it stops and asks you to check the files. Do not combine multiple sessions from the same person. The software cannot recognize a reader who restarts. **Save session summary** exports per-session and group metrics without names, dates, case labels or raw estimates. Session IDs can still link the summary to someone's original responses. Keep the summary private and separate from response files.

## Interpret it

Compare the first pass to the **fixed original** two-component partial least squares model on the same readings. Report all-case error first, then the proportion reported and error for both methods on the identical reported subset. The second pass compares changes in mean absolute error between advised and unadvised cases. Negative model predictions remain in the original score. A floor at zero and a 254 nm line are secondary comparisons. The later zero-intercept model was designed after seeing these cases and does not supply advice.

The [protocol](PROTOCOL.md) explains the limits. The two forms differ substantially in difficulty. Across the 24 cases, 21 lab values fall outside the matching training range. Readers can extrapolate from 250–700 nm spectra, but cannot use field context. The group display shows the median of session RMSE values for each form and exposure group. It counts how many had lower, equal or higher RMSE than the original model before rounding. The median advice benefit includes only complete second passes. Keep results by reader and form. The samples share dates and locations. A small exercise cannot establish rover accuracy or a general winner.

## Rebuild and verify

Use the paired outputs of the [Harvard Forest study](../stream_study/README.md) from the repository root. The builder checks the measurements, test split, lab values and original predictions. Use an empty target directory.

```sh
python3 -B tools/science_review/reader_study/build.py "$ROVER_STREAM_EXAMPLES" "$ROVER_STREAM_PREDICTIONS" tools/science_review/build/reader
node --test tools/science_review/tests/reader.test.cjs
python3 -B -m pytest -q tools/science_review/reader_study
node tools/science_review/tests/reader_workflow.mjs
```

The browser test uses the same local prerequisites as [Science](../README.md#test) and accepts another output directory as its first argument. It exercises the complete flow using invented answers. Its screenshots and printouts have no value as reader results. The forms contain the training examples, query curves and checks for matching suggestions. They omit query lab labels, dates, station names and fitted values. This separation limits accidental exposure. It cannot prevent deliberate lookup of public records.

Data from Fichot, Whittington, Hong, Kaiser and Ghosh (2026), [Harvard Forest HF459 v1](https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). We paired the measurements and created the reader forms, numerical estimates and comparisons.
