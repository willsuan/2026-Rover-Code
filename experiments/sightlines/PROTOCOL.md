# Could a different line of sight help?

This is an **exploratory analysis of already scored simulations**. The [paired layout results](../witness_layout/RESULTS.md) and the [earlier visibility bounds](../witness_layout/OCCLUSION.md) motivated the question. The same starts have already been inspected. This study cannot provide an independent validation set or authorize a camera change.

## Question

An extra translated view with 50 mm of travel yielded one more decoded reference than a fresh fixed view in the shifted group, and no improvement among completed matched placements. Is the chosen direction wasting an opportunity to uncover the print? Count how much black area would remain covered even if a designer had access to the true geometry and could move either camera separately in any horizontal direction. A visible mark may still fail to decode. A partly hidden one may be readable.

Keep the original physical transfer, calibration, print scatter and nominal layout. Rebuild the transfer and check its identity. Include every missing eye and witness combination on settled releases. Preserve the separate counts for initial requests, completed releases and other windows. Keep contact stops out of the design question. Use no motion from the arm or tool. Never pass true geometry or this optimistic design calculation into a release reviewer.

## Measurements

Use the earlier camera centers and the same three tool boxes and static obstacles in the snapshot. Ignore the arm, image boundaries, blur, decoding and mount feasibility when estimating geometric opportunity. The objective is the fraction of the ideal black area of a 36 mm square behind one or more of those solids, measured in the plane of the print. Integrate overlapping shadows once. Use the part of each solid at or above the table and the printed plane. Distinguish this area from the earlier image-plane pixel counts and numbers of completely hidden black cells.

For each missing eye and mark, compare zero translation with a horizontal disk of radius 50 mm. Also run a 200 mm **sensitivity check**. Report numerical lower and upper estimates of the best achievable area in each disk. Aim for gaps of at most 0.25 percentage points and retain any larger gaps. Report how many detections still have more than 0%, 10%, 50% or 90% of the ink covered according to the lower estimates. Treat differences below 0.0001 percentage points as numerical ties. Check monotonicity, compare against a separate ray test and retain the previous sufficient guarantees.

## Sensor counterfactual

Keep the original single target selection per settled release with missing marks. Compare the original repeat, the original depth-based displacement and the 50 mm geometric solution with the smallest found hidden fraction. Preserve independent extra-exposure noise, shared between methods. Use the original reader and its 1.5 mm mark-center tolerance. Save paired transitions for the same sample and separate counts for the two appearance groups. If a motion clearer in area fails to improve decoding, report it. This oracle minimizes hidden area, so its decoding rate cannot bound the decoder. No additional image may influence the original registration or placement.
