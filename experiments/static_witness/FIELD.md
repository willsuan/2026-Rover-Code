# What the two images cannot distinguish

Moving a camera can look like moving a nearby landmark. Depth does not automatically remove that ambiguity. Consider a body point expressed in homogeneous coordinates **p**, and a transform **C** from the base to one camera. Let **G** be a rigid rotation around the vertical axis through the arm base.

If the lens moves by **G**, its new base-to-camera transform is **C G⁻¹**. The point then has optical coordinates **C G⁻¹ p**. Leaving the camera fixed and moving the point by **G⁻¹** gives exactly those same coordinates. Moving the camera and point together produces **C G⁻¹ G p = C p**. These identities apply to depth and to both image coordinates. They also hold independently for the second camera.

The [numerical check](field.py) tests 27 points at three heights in each view, with yaw changes of ±0.015 and ±0.020 radians. Across both identities, the largest absolute coordinate difference was below 1.8 × 10⁻¹³ auxiliary pixels and 1.2 × 10⁻¹³ mm in axial depth. [Checked output](field.json)

This statement concerns a projected point. The surrounding images can differ through occlusion, lighting, noise, a stationary gripper or a surface that did not rotate with that point. The moving-landmark test re-renders those other surfaces. It asks what an observer can still infer when an apparently independent object also moved.

## Can the table edge settle the question?

The virtual tool fixture has a rectangular top surface. We checked the four **outer pixel boundaries** of each full field of view, including the half-pixel border. The 160 × 160 range sensor and 640 × 640 auxiliary sensor have the same angular extent in this fixture. The calibration code uses fixed look poses across the tested styles.

A pinhole ray through each corner intersects the horizontal support in front of the camera. The denominator of this plane intersection never vanishes over the image because it is linear and has the same strict sign at all corners. The projected footprint is the convex quadrilateral bounded by those corner intersections. A rectangle that contains all four corners contains the whole footprint.

For each corner at horizontal base radius ρ, its maximum motion through 0.020 rad of yaw is 2ρ sin(0.010). Subtract this conservative motion bound from its nearest signed distance to a table edge.

| Camera | Minimum remaining distance |
| --- | ---: |
| First | 26.28 mm |
| Second | 38.05 mm |

Thus the support boundary cannot enter either original view during any of the simulated lens perturbations. The check uses true fixture dimensions **only in this evaluator**. The [stationary feature reader](evidence.py) gets no bench size, outline or simulator geometry.

```sh
python -m static_witness.field experiments/static_witness/field.json --verify
```

A camera with a wider native field, an independently anchored visible feature, or a measured reference outside the shared motion could provide additional information. The present result makes no assertion about those options on a real rover.
