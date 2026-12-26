# A separate geometric check of hidden marks

The held comparison has already been scored. A 50 mm lateral move from the optical diagnostic did little to recover the missing squares. Does this mostly reflect a weak choice of direction? This **post-hoc** check uses the same held starts. It cannot change the reader or supply new independent evidence.

## Separate camera opportunity from stops

Keep all starts, releases and contacts in the primary results. For this question, distinguish actual completed releases from any view taken during a failed motion. A camera move on a frozen stopped state cannot make that transfer viable. Generate no new motion. For each completed release with a missing detection, reproduce the exact planner and transfer identity and the final controller state. Use true geometry only in this separate explanation of occlusion.

## A sufficient condition for every horizontal direction

Let p be a point on the printed mark, c the original camera center, and δ any proposed horizontal camera translation of length at most r. A point between the printed mark and the moved camera has coordinates

```
x(t) = p + t (c − p) + t δ,     0 < t < 1.
```

For an oriented blocking box with center b, unit local axis a and half extent h, a sufficient condition along that axis is

```
|a · (p + t (c − p) − b)| + t r ||a_xy|| < h.
```

Each of the two signs gives a linear inequality in t. Intersect these intervals over the three axes and four corners of the printed square. Also require the entire section to be above the table. If the interval is nonempty, a common section of the viewing pyramid is strictly inside the same solid for **all** allowed horizontal translations. The property extends from the four corners to the entire square by convexity. A tiny interior margin keeps touching faces out of the certificate.

Repeat separately for the individual black cells of each ideal 6 × 6 print, including the border. Each certified cell is a lower bound on physically hidden ink even if the whole square cannot be certified. Check all tool boxes and fixed barriers at 0, 25, 50, 100 and 200 mm. A missing certificate makes no claim about visibility. The test excludes any effects of blur, thresholding and image interpolation. It cannot predict decoding from partially visible markers. It makes no mechanical or camera-mount feasibility claim.
