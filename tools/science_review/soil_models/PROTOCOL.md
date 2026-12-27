# Does a more complex regressor transfer to a new field?

**Exploratory follow-up.** This design was written before scoring these comparisons. The [original ridge results](../soil_study/README.md) on these same samples were already known, including frequent selection of the smallest penalty. Reusing the fields rules out a fresh confirmation.

## Data and test

- Use [Zenodo 10691695, version 1.0](https://doi.org/10.5281/zenodo.10691695), the neighboring checked reader, and all 386 mean laboratory reflectance spectra. Predict only the published soil organic carbon reference `Corg` in g/kg. Preserve every point, depth and date in its field.
- Treat **420–780 nm** as primary. Also report 350–1000 and 350–2500 nm separately. Use all recorded integer wavelengths in each closed interval without derivatives, handpicked bands, sample filtering or clipping. No instrument match is assumed.
- Use exactly the original six outer field partitions. Reserve each field in turn. For each of its five remaining fields, fit on the other four and predict the fifth. Sum squared errors across all five inner validation fields, weighting each row equally. Recompute all preprocessing and scales inside each fit. Choose settings separately per family. Refit on the five development fields before predicting the outer field.
- Field and point IDs are reserved for partitioning and reporting. No data from an outer field participate in selecting models for its predictions. No tunable parameter is chosen on pooled outer scores.

## Candidates

1. Mean training carbon.
2. Least-squares line with intercept on mean reflectance within that window. Use mean training carbon for constant brightness.
3. Centered linear ridge with penalties from 10⁰ to 10⁻¹² in descending decades, relative to total centered spectral sum of squares. Also report the original 10⁰ to 10⁻⁸ grid under this **same new inner split** as a diagnostic.
4. Single-response partial least squares (PLS) with centered predictors and response, without variance scaling. Compare 1 through 24 and 32 components. Reuse the last prediction when rank is exhausted.
5. Gaussian kernel ridge on the same raw bands. Use exp(−b × squared distance / median positive squared training-pair distance) with b in 0.01, 0.1, 1, 10, 100. Center the kernel relative to training rows and add the training response mean. Use the same 13 ridge penalties relative to the centered kernel trace.
6. Also report a deployable selection rule for this comparison. Choose among mean, brightness, expanded ridge, PLS and Gaussian kernel ridge using only each outer fold's inner scores.

Prefer listed order on exact ties. Within kernel ridge prefer smaller b first, then larger penalty. The original grid is a subset of expanded ridge and is excluded as a duplicate from family selection.

## Reading the results

Primary metric is pooled leave-one-field-out RMSE on the visible interval. Report MAE, bias (prediction minus reference), R², each individual field, mean of the six field RMSEs and worst field RMSE. Use each evaluation set's own mean for the R² denominator. Compare PLS and Gaussian kernel ridge separately against expanded linear ridge. Call a gain consistent only if pooled RMSE and mean field RMSE decrease, worst field RMSE does not increase and at least four fields have lower RMSE. This is a descriptive check on six fields. No population significance, molecular identification, or rover performance claim follows.
