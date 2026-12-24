# Look inside the stereo measurement

On development section 22 the original estimator retained every pair but 10 m chord lengths exceeded the reference by a median 71 mm. Reducing the relative influence of disparity from 1.0 to 0.1 during a four-increment adjustment helped the terminal estimate and moved the rolling 10 m median absolute error to 67 mm. The 95th percentile remained above 117 mm. This motivates a direct check of how stereo matches provide the scale. This is exploratory follow-up on the same development recording.

Retain the original two-time estimator, calibration, feature locations, connected intervals, point membership and geometric vetoes. Compare the original disparity from normalized patch correlation to two estimates initialized by it.

* Use forward and reverse Lucas–Kanade around the original coordinates in each eye. Allow vertical displacement as a diagnostic. Average the two signed disparity estimates where both updates agree. Use only the current stereo pair.
* Optimize a local sloped patch and brightness adjustment. Estimate the disparity at the left feature, its two spatial derivatives, vertical alignment residual, relative contrast and offset. Downweight inconsistent intensities. Refuse excessive changes or ill-conditioned measurements.
* Never create a new disparity, alter the eligibility of an original pair or claim a calibration change from a lower residual. A failed measurement refinement keeps the original value. Treat an identical location shared across successive matches as one measurement. Count rejections, changes in range and vertical alignment, and the effect on the complete position estimate.

Fit no scale, translation or rotation after the fact. Use the same [held-out decision](PROTOCOL.md). Report if the additional computation buys nothing. The geometry and lens assumptions should be measured again on CU's installed camera.
