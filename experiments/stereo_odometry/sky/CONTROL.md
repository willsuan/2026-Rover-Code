# Handling a failed numerical check

The original selection is recorded in [SELECTION.md](SELECTION.md). All 24 direction traces for 05 and 11 had been sealed when a no-vectors sanity check stopped the first analysis. It compared horizontal RMS to within 0.1 micrometre. That tolerance failed. The forecasts, snapshots and measured trajectory are unchanged.

The unaided control applies each stereo matrix directly. All eight observers return relative rotations through `R.T @ (R @ delta)` in the absence of any measurement. The matrices from the serialized stereo records are very nearly orthogonal. Over hundreds of intervals the transpose is an imperfect inverse. The difference from the direct path reached 0.734 micrometre. A separate replay of those matrix operations, with no observer and no angle updates, matched every position of every blind observer exactly on both routes.

Replace the aggregate numerical check by **exact coordinate equality** to that replay, retain the direct path comparison, require zero measurement counts, and report peak divergence. Change only this diagnostic, record the new selection digest and require the complete development record to agree apart from the diagnostic source digest. Retain the original pass rule and its two routes. Any different result is cause to stop.

Before replacing the check the SHA-256 of the sorted checked trace list (`LC_ALL=C shasum -a 256 *.json` inside `held`) was `097d671ddf60e163937830d43cac8494b96881cae11939083a98a5049f1d8ca1`. Original `study.py` digest `36171078c91b0de92a5aa6b2a3e6f3d4a48f1f1abbc0a05d20de2b612d5f5d13`. The diagnostic was revised after seeing the blind discrepancies. The undisturbed paths and the perturbed paths were already fixed.
