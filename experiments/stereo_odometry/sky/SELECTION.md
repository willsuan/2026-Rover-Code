# Frozen choice before routes 05 and 11

[Protocol](PROTOCOL.md) · [Estimator](estimator.py) · [Other candidates](explore.py)

Use **steady**, the filter with horizontal solar updates and a visual direction random walk of 0.018 degrees per square root metre. Keep the base inclination deviation at 0.8 degrees, solar deviation at 0.38 degrees and drift prior at zero. The fixed site and solar coefficients follow [NOAA's solar position equations](https://gml.noaa.gov/grad/solcalc/solareqns.PDF). They approximate a direction in local east, north and up at the angle timestamp. No per-frame position observation enters that calculation.

For each 3D displacement use the preceding camera rotation as the map transform. Carry the measured relative orientation forward in pieces to each angle timestamp. Constrain tilt by gravity and only the vertical-axis rotation by a horizontal sun observation. Account for a nominal 30 ms timing uncertainty, downweight innovations above a normalized squared distance of nine and reject discrepancies over 20°. Bound each corrective rotation to 0.7°. Retain the previous position. The covariance is an internal weight model without a field uncertainty guarantee.

## Development cost

The entire launch prefix contributes to horizontal RMS, including its zero start. Divide by distance traveled on that prefix before averaging equally over the five sections. Of 40 methods and controls, steady scored 0.4060%, closely followed by a fixed-gain solar update (0.4129%) and a fixed-gain anchored update (0.4197%). The latter two used a tilt gain of 0.01 and solar gain of 0.025. Estimating an additional drift per metre did poorly. Five related routes and many candidates create a material risk of overfitting.

The table gives **RMS / last horizontal error in metres**. The older solar arm uses tilt and the original start observation as a reference.

| Development section | Vision | Tilt | Older solar | Steady |
|---|---:|---:|---:|---:|
| 22 | 0.516 / 0.791 | 0.479 / 0.714 | 0.984 / 1.542 | 0.491 / 0.782 |
| 20 | 7.321 / 12.395 | 7.431 / 12.574 | 2.863 / 4.719 | 1.393 / 2.417 |
| 12 | 20.008 / 43.941 | 19.660 / 42.904 | 2.281 / 3.934 | 1.523 / 2.700 |
| 04 | 6.894 / 15.412 | 7.174 / 15.831 | 2.148 / 3.895 | 0.874 / 1.327 |
| 18 | 0.319 / 0.787 | 0.335 / 0.870 | 0.556 / 0.900 | 0.537 / 0.846 |

The 04 and 18 comparisons stop at the first gap. Vision alone remains better on 18. Section 21 stopped immediately and 08 had under one metre of launch motion. They only exercise missing or weak evidence. All seven sections were already seen.

The selection SHA-256 is `8f2ef3c2db0a3bddbb0827d531f7d5d51e66f3f52f85281a18a1cd167d657b83`. It binds the candidate scores, five development and two diagnostic trace identities, estimator code, event model and scoring logic. The image archives on the two new sections can be downloaded and checked by hash in advance. Keep their contents and all scores closed until this decision is committed. Report the two reserved sections separately even if the new filter fails either one.
