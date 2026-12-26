# Two agreeing cameras can share the wrong origin

On the [registered synthetic comparison](PROTOCOL.md), a shared 8 mm error made the uncorrected optical reviewer miss every real matched hit and confirm four misses. Surveying the table and checking the raised gripper recovered 54 genuine confirmations with no false confirmation on that condition. Requiring every reference cost 23 genuine confirmations on nominal images. A coupled reference and encoder fault could still defeat the checks.

## Primary outcome

All 192 matched starts count. Of 123 verified transfers, 81 finished inside the 5 mm goal and 42 outside. There were 69 earlier holds. The independent check changed true confirmations by **+28.13 percentage points** [21.88, 34.38] against the uncorrected view after the 8 mm shift. False confirmations changed by −2.08 points [−4.17, −0.52]. Under nominal registration the corresponding differences were −11.98 points [−16.67, −7.29] and zero. Intervals use 4,000 paired resamples of whole starts.

The 96 shifted-appearance requests had 26 holds and 70 verified transfers with 43 hits. After the 8 mm change the uncorrected view confirmed zero hits and three misses. The independent check confirmed 33 hits and zero misses. A total of 98 matched and 57 shifted transfers had a nonzero physical impulse before the final observation. No grip losses, mechanical refusals, unintended contacts, additional contacts, wrong-tool proposals or other transfer failures occurred in these starts. All 72 non-target requests stayed held.

## The same placements under ten reference conditions

Entries give true / false confirmations on the same 192 matched starts per row. Rows are repeated sensor conditions. They must never be summed as independent transfers. The complete report also contains the shifted cohort and supplemental controls.

| Condition | Raw | Plate only | Checked plate and witnesses | Independent | Fallback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 77 / 0 | 76 / 0 | 54 / 0 | 54 / 0 | 77 / 0 |
| Both frames shifted 8 mm | 0 / 4 | 76 / 0 | 54 / 0 | 54 / 0 | 54 / 0 |
| Common translation and rotation | 5 / 0 | 76 / 0 | 54 / 0 | 54 / 0 | 54 / 0 |
| One shifted eye | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Tilt | 75 / 0 | 74 / 0 | 1 / 0 | 0 / 0 | 63 / 0 |
| Moved plate | 77 / 0 | 2 / 3 | 0 / 0 | 0 / 0 | 77 / 0 |
| Moved plate and witnesses | 77 / 0 | 2 / 3 | 1 / 1 | 1 / 0 | 77 / 0 |
| Missing witness | 77 / 0 | 76 / 0 | 0 / 0 | 0 / 0 | 77 / 0 |
| Encoder bias | 77 / 0 | 76 / 0 | 54 / 0 | 0 / 0 | 0 / 0 |
| Coupled rotation and encoder bias | 77 / 0 | 2 / 5 | 2 / 3 | 2 / 3 | 2 / 3 |

The independent method requires all plate, witness and plane checks plus the arm. In the 8 mm case, correction came from the plate geometry. The added arm test did not improve the checked method's 54 true and zero false confirmations there. Its value appeared when the plate and witnesses moved together.

**A wrong registration can still yield a correct classification.** Count an accepted frame as inaccurate if its maximum deviation across the 250 mm survey disk exceeds 1 mm. Under shared marker motion, 88 such frames passed the checked method. The arm test rejected 86 of those, a reduction of 44.79 points [38.02, 51.58] over all matched starts. It removed one false confirmation [0, 1.56 percentage points] and kept one genuine hit. The two remaining accepted frames both exceeded the registration tolerance. In shifted scenes it reduced inaccurate admissions from 54 to one and removed one false confirmation.

The deliberate coupled fault fooled both sensor families. The arm and reference marks carried opposite modeled rotations that became consistent after the proposed correction. All 83 matched and 51 shifted accepted frames exceeded the registration tolerance. There were three and two false confirmations. The measured geometry cannot establish which supposedly fixed reference moved when the error sources align.

## What the witnesses cost

In the nominal matched cohort the two views shared a median of nine measured marks. Every auxiliary image had at least some projected ink hidden by a solid. Of 123 captures, the checked method admitted 86. A missing independent mark accounted for 35 refusals, an inconsistent plate for one and an incomplete plate for one. In shifted imagery the corresponding counts were 54 accepted, 15 missing independent marks and one inconsistent plate.

Among the 86 matched frames admitted after the shared 8 mm shift, the 95th percentile maximum registration error was 0.205 mm. The 95th percentile handle-center error was 0.409 mm. The original optical radius covered 85 of the 86 center errors. Adding the registration margin reduced true confirmations from 54 to 51 and removed no additional false confirmation. These conditional figures omit withheld frames. They do not establish field accuracy.

Checking just the gripper against the unmodified view identified all 123 matched 8 mm shifts. However, it accepted 100 inaccurate frames under tilt, 18 under a one-eye shift and two under the common translation and rotation. The fallback uses uncorrected depth whenever that test agrees and can inherit these failures. It retained nominal availability at the cost of admitting some inaccurate frames. The plane test and independent reference discipline remain important.

## Runtime

Warm elapsed time in milliseconds, median / 95th percentile on the first 18 available matched windows. Each column uses the same images and slides. The paired 8 mm shift changes only the reported camera transforms. Clocks exclude file decoding, physics, rendering and physical observation time.

| Reader | Nominal | Shifted 8 mm |
| --- | ---: | ---: |
| Raw | 129.7 / 138.8 | 129.3 / 146.0 |
| Arm only | 133.2 / 142.5 | 134.5 / 145.8 |
| Checked | 159.1 / 185.4 | 158.7 / 184.3 |
| Independent | 161.2 / 184.8 | 160.8 / 188.3 |
| Fallback | 136.0 / 140.7 | 296.6 / 317.3 |
| Single-solve fallback | 134.5 / 139.6 | 164.0 / 190.1 |

The [single-solve diagnostic](portable.py) checks the gripper before fitting a tool pose. Where an 8 mm change forces a second reference check, the median CPU cost fell from 294.0 to 162.0 ms on this host. Each timed response was checked against the chosen reference, verdict and numerical pose.

## Synchronized examples

The [demo command](README.md#reproduce-the-study) saves the exact raw arrays and sensor metadata along with selected traces. Each comparison changes the reading of one release.

* `reference-matched-44-correction` has paired grayscale views at close, lift and arrival at 1,888, 3,406 and 6,412 ms. At 10,398 ms the shifted view estimated 10.609 mm. The checked view estimated 2.470 mm against a true 2.516 mm.
* `reference-matched-36-occluded` has one visible base witness in the second eye and none in the first. The strict check withheld despite a true 0.532 mm hit.
* `reference-matched-145-shared` is a misleading 2.577 mm estimate against a true 5.671 mm. The arm rejected the correction.
* `reference-matched-132-coupled` is the failure to show alongside it. A 3.067 mm estimate passed both checks against a true 10.465 mm miss.

These are simulated grayscale projections and noisy axial measurements. The earlier arm survey, print tolerances, rigid mount and joint noise all come from a synthetic fixture. Actual camera visibility, frame timing, independent calibration and mechanical clearance remain unvalidated.
