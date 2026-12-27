# Exploratory class reliability screen

Freeze these checks after the [first visible-band comparison](README.md) and before running this follow-up. Keep the original report intact. The same measured library, feature definitions, axes, model fits and specimen rules apply. No additional sensor data is available.

## Fixed rules

Use the 420–780 nm interval only, for Shape and Ridge separately. Within every training set, hold out each specimen in turn, fit on the rest, and save the predicted class and distance risk. Refit on all training groups for the actual query. The query label, sensor, outcome and outside spectra never enter calibration.

1. **Base** uses the original training 80th percentile risk cutoff.
2. **Strict** applies a simple 40th percentile cutoff instead.
3. **Screened** requires Base and a reliable predicted class. For each predicted label, count the successes among all leave-one-out guesses of that label. Require (successes + 1) / (guesses + 2) ≥ 0.8. This is a smoothed empirical fraction. Even a flawless label needs three predictions. Rare classes may be rejected systematically.
4. **Matched** uses only a global risk cutoff. Pick the kth smallest training risk, where k is how many training guesses satisfy Screened. Reject all when k is zero. Count ties. This matches training coverage, without enforcing matching test coverage.

Use nearest rank and include the threshold in all four rules. Compare accepted correct and erroneous known labels along with false matches on outside minerals and artificial blends. Check whether the class screen improves on a stricter global rule at similar useful coverage. Report losses, including class-specific refusals.

## Three comparisons

- **Existing five folds.** Reuse all 69 Beckman known specimens, 41 outside groups and 416 held-pair linear blends. This source has already been inspected. Check that Base exactly recovers the prior counts.
- **One model across instruments.** Exclude from training every Beckman group with an ASD query of any selected label. Train and calibrate on the remaining 53 Beckman groups. Score all 20 ASD known and 11 outside groups, with a separate line for the four known groups unique to ASD in our selection. The earlier study has already reported aggregate outcomes on these groups. The entire test set is now specimen-disjoint from the one model. This is a transfer diagnostic on a reused archive.
- **Additional outside labels.** With that same 53-group model, score previously unscored ASD mineral groups whose specimen tokens match HS followed by digits after dropping dot suffixes. Require grade a or b, AREF, one entry per identifier in filename order, labels outside both prior lists and identifiers absent from the original selected records. Inventory alone gave 49 potential groups across 48 labels. Report coverage and accepted outside cases. These add a fresh rejection check, not an independent site or a fresh known-class accuracy estimate.

No method, cutoff, class list or wavelength changes after looking at these outcomes. An abstention does not establish a sample’s composition. This study cannot validate a physical sensor.
