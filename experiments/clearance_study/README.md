# Bounding the distance to an articulated rover

[Protocol](PROTOCOL.md) · [Portable geometry](../../ros2_ws/src/rover_replay/rover_replay/clearance.py) · [Pinned mechanism](../rover_dynamics/placeholder.json)

For a planned stop beside a vertical post, the distance of interest is between its horizontal location and the projection of any rover solid. This implementation applies to the cylindrical tire fixture only. The body has x forward, y left, z up. The transform into a gravity-aligned frame must be an orthonormal rotation within 0.35 rad of level. Positions, dimensions and errors are in metres. Angles are in radians.

## Lower bound with no joint observations

All hinges in the fixture turn about body y. The six tire centers remain on the planes y = ±0.465. Capsule centerlines remain on y = ±0.366. On either side, take the greater of the rear link length and the sum of the rocker-to-bogie length and the longer bogie-to-wheel length. Call this maximum distance `R`. The center of every wheel and each point of each link centerline has x,z radius no larger than `R` for **any** hinge configuration. No model of gravity, support, motor loads or static joint equilibrium is needed for this step.

For each unit horizontal direction `n`, rotate it into the chassis to obtain `v`. Let `s = hypot(v.x, v.z)`. The signed extents along `n` can be bounded by

* `v.y y_axle + (R + 0.14) s + 0.045 |v.y|` for the tire cylinders on a side.
* `v.y y_pivot + R s + 0.025` for the suspension capsules on that side.
* `0.0725 v.z + 0.44 |v.x| + 0.36 |v.y| + 0.1375 |v.z|` for the combined hull and permitted load box.

For one envelope, any positive difference between the post projection and this upper extent is a lower bound on its distance. Take the maximum of these differences over 64 directions, then the minimum over the envelopes, then floor at zero. Finite sampling can weaken this bound. It cannot improve it past the true distance. Also retain the original containing-ball lower bound. The upper bound uses actual points within the hull. Test six projected lateral segments and minimize analytically along each.

## Optional information about articulation

For an angle reading with bounded error `e`, a point on a rotating link of length `L` travels at most `L e`. The bogie link rotates by the sum of the rocker and bogie angles. Its tip displacement is at most `(L_rocker + 2 L_bogie) e` for per-angle bound `e`. Use that displacement to enlarge every support value for the corresponding wheel. For a conservative upper bound, sample 64 rim points, minimize along each cylinder generator, and add the center displacement. Spinning the wheel does not change the cylinder. The capsule bound is unchanged. New information can tighten either side. It is only valid within the declared angle errors.

A bias stress case adds 0.22 rad in all four channels while reporting 0.025 rad uncertainty. A plausible reading can lead to a completely invalid distance decision. The simulated measurements are hypothetical. They do not establish the presence, calibration, synchronization or independence of joint sensors on a CU vehicle.

The separate [physical reference](../post_approach/physical.py) uses transforms from a MuJoCo forward position solve and inscribed cylinder polygons. A 0.14 m radius wheel and 128 sides imply a maximum sagitta of `0.14 (1 − cos(π / 128))`. For comparisons against the independent reference interval, pad new decisions outwards by 50 micrometres to cover the sagitta plus 2 micrometres of reference arithmetic allowance. Also preserve the original camera uncertainty for each exposure. A true physical deployment needs surveyed tires, load and appendages, frame uncertainty and dimensional tolerances.

## Reproduce

Use the [approach study](../post_approach/PROTOCOL.md) environment. Set `R` to the directory containing the completed `posts` archive.

```sh
python -m pytest -q experiments/clearance_study
python -m clearance_study.audit "$R/clearance-audit.json"
python -m clearance_study.inspection "$R/posts" "$R/clearance" combined offset test higher
```

Repeat each of the last two commands with `--verify`. The first rebuilds the numerical audit and compares its measurement digest. The second re-renders the exposures, reconstructs each physical trajectory, and checks the original and adjusted decisions byte for byte. The archived review can be separated by condition. Use one writer per condition.
