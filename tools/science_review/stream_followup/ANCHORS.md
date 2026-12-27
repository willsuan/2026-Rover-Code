# Exploratory follow-up after inspecting the first comparison

The first run exposed a directional failure. In the primary split all three impossible PLS outputs came from Upper Arthur. Fourteen observations were below the training range at 254 nm, eight were above and only two inside. The simple proportional fit had lower error in the low group. The spectral fit had lower error in the high group. This direction also separates the two brooks. We cannot identify the cause from these data.

The following additional variants were specified after those subgroup results. They reuse the four splits. They cannot serve as prospective tests. No coefficients or cutoffs are optimized on held-out labels.

- **Low proportional.** Switch to a proportional 254 nm line below the training minimum at 254 nm. Retain full PLS elsewhere. This explicitly exploits the observed asymmetry.
- **Zero intercept.** Fit the same number of PLS components without centering. The resulting linear function passes through zero. This leaves signed weights unrestricted.
- **Tapered intercept.** For a spectrum below the training minimum at 254 nm, hold spectral shape constant and scale the spectrum up to that minimum. Multiply the PLS estimate there by the original-to-minimum signal ratio. This connects the boundary to zero continuously. Elsewhere leave PLS unchanged.
- **Ratio bounds.** Restrict the raw full-spectrum PLS prediction divided by the observed coefficient at 254 nm to the minimum and maximum such ratios in training. Multiply back by the observed coefficient. This assumes the training span of carbon per unit absorption transfers.

Keep negative predictions for each new fit. Count numerical changes separately from zero flooring. A smooth model and a nonnegative one need not be accurate. Compare every result with the original PLS, the floor and the constrained line. A change of model on this archive alone cannot validate a field estimate.

Report the primary split by brook and score each other split. Reuse the same folds without dropping any readings. Also examine a fixed no-label sensitivity test for a hard switch by evaluating the fitted functions infinitesimally below and above the training minimum on rays through each training spectrum. Use a relative optical perturbation of ±0.000001 and report maximum absolute prediction jump. Such rays are numerical perturbations, not additional water observations.
