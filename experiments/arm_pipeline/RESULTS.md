# Which placements survive the final observation?

A measured wrist change or a new grip gave **83 true confirmations out of 192 matched requests**, up from **73** with fixed planning. The paired increase was **5.21 percentage points** with a 95% interval of **2.08 to 8.85**. All 192 requests count, including 65 retained holds. There were no observed false confirmations on nominal sensors. A coupled reference error increased false confirmations from three to four. The extra proposal checks also made planning slower.

These are synthetic results for a stationary arm, a particular tool and a **free final heading**. Neither movement nor deployment on the rover has been tested. No placement claim transfers to a task requiring a specific direction.

## What was frozen?

The [protocol](PROTOCOL.md) specified the four policies, existing weights, fresh seeds and primary outcome. A separate 36-request pilot preceded the frozen comparison. All distinct proposals were sealed before simulation. The same camera capture, measured target and exogenous disturbance were used across policies on each start. Every observed answer, including refusal reasons, agreed with the earlier reference calculation on the same inputs. The [report and examples](SHA256SUMS) have deterministic checksums. CPU timings are specific to one run.

All 392 requests completed and the report was independently recomputed from the sealed records. A second physical simulation reproduced all 192 matched requests and the first 16 shifted requests before stopping. The remaining shifted and non-target records have only one complete generation.

## From proposal to true confirmation

Numbers in each row count starts. The transfer column counts independently verified, visible transfers. The first 5 mm column uses the handle center at the last controller sample. The second also requires a settled, supported tool and open gripper after the follow-up observation. True confirmations require both a real second-column hit and a positive nominal measurement.

| Starts | Policy | Holds | Transfers | Initial ≤5 mm | Final ≤5 mm | True confirmations | Missed hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched 192 | Fixed | 71 | 121 | 105 | 77 | 73 | 4 |
| Matched 192 | Turn | 71 | 121 | 116 | 83 | 79 | 4 |
| Matched 192 | Contact | 65 | 127 | 111 | 81 | 77 | 4 |
| Matched 192 | Combined | 65 | 127 | 122 | 87 | 83 | 4 |
| Appearance 128 | Fixed | 25 | 103 | 97 | 69 | 64 | 5 |
| Appearance 128 | Turn | 25 | 103 | 102 | 74 | 69 | 5 |
| Appearance 128 | Contact | 25 | 103 | 97 | 69 | 64 | 5 |
| Appearance 128 | Combined | 25 | 103 | 102 | 74 | 69 | 5 |
| Non-targets 72 | Every policy | 72 | 0 | 0 | 0 | 0 | 0 |

There were 138 distinct physical attempts on the matched requests and 108 under appearance shift. No wrong-tool proposals, post-proposal mechanical refusals, losses, unintended contacts, later contacts or other failed transfers occurred. No non-target moved. These observations cannot establish how often rare failures occur.

* **Matched wrist search** triggered on 16 of 121 admitted grips and replaced 11 releases. Six extra final hits were confirmed, on requests 78, 94, 95, 166, 174 and 178. The increase over fixed was 3.13 points [1.04, 5.73].
* **Matched contact reconsideration** covered 35 leverage holds and 10 paired-color holds. Six alternatives survived. Four yielded additional confirmed hits, on 9, 65, 101 and 165. The increase was 2.08 points [0.52, 4.17]. The other two admitted contacts missed after the disturbance.
* The two routes apply on disjoint requests. Their gains add exactly. There were no lost nominal confirmations relative to fixed. Under **appearance shift**, wrist search triggered six times and changed five releases. All five gained a true confirmation, on 55, 77, 105, 109 and 110. None of the 18 leverage holds yielded a new contact. The separate combined change was 3.91 points [0.78, 7.81].

Intervals are 4,000 paired whole-start bootstrap percentiles. The additional comparisons are descriptive. There is no pooling of shifted scenes, sensor conditions or repeated policies.

## The release can move

The [hidden pulse](../release_mixture/PROTOCOL.md) was present in 97 of 127 matched and 85 of 103 shifted combined releases. The placement count fell by 35 and 28 respectively between the initial and final checks. No initial miss became a final hit on either combined condition. On matched 10 the wrist change reduced the initial error from 17.06 mm to 0.40 mm. The final error was 12.08 mm and the observer correctly reported outside. On 51 a 1.48 mm initial placement finished 8.31 mm away, slightly worse than the fixed 7.51 mm miss. An extra accurate initial release need not improve the final count.

The changed wrist branches also took longer in simulation. On 11 matched changes the median absolute turn change was 0.25 rad and the mean was 0.55 rad. The median additional motion time was 86 ms, the mean was 772 ms and the 95th percentile was 3,336 ms. On five shifted changes the median additional time was 1,136 ms. A newly admitted contact has no corresponding executed baseline. Median controller time on all 127 matched combined attempts was 9,066 ms before the separate 300 ms hold and 400 ms observation.

## Can the reviewer distinguish a miss?

Each row uses the same physical endpoints of the combined policy. Withheld includes the 65 and 25 planning holds for matched and shifted. The moved and common tests change the observed evidence and preserve the physical trajectory.

| Starts | Sensor condition | True | False | Missed hits | Withheld |
| --- | --- | ---: | ---: | ---: | ---: |
| Matched | Slides alone | 87 | 40 | 0 | 65 |
| Matched | Original paired depth | 83 | 0 | 4 | 65 |
| Matched | Nominal review | 83 | 0 | 4 | 65 |
| Matched | Both cameras moved | 83 | 0 | 4 | 66 |
| Matched | Common reference error | 0 | 4 | 87 | 139 |
| Appearance | Slides alone | 74 | 29 | 0 | 25 |
| Appearance | Original paired depth | 69 | 0 | 5 | 25 |
| Appearance | Nominal review | 69 | 0 | 5 | 25 |
| Appearance | Both cameras moved | 69 | 0 | 5 | 25 |
| Appearance | Common reference error | 1 | 1 | 73 | 87 |

The original paired depth measurement and the additional registration checks retained the same nominal confirmations. Moving both lenses by 0.015 rad caused one extra matched withdrawal. The common error leaves the lenses in place, rotates the surveyed references and biases both turret feedback and the held request. On the matched common error the earlier stationary depth vetoed 73 corrections and one more observation lacked a witness. All 53 accepted reference corrections were still exposed to that error. False confirmations occurred on matched 131, 136, 137 and 160, and shifted 48. The fixed comparison also failed on all except 131. A common bias remains unresolved when independent geometry is missing or ambiguous.

## Computation on one host CPU thread

Values are median / 95th-percentile CPU milliseconds. Planning includes all requests and runs on decoded input. The nominal terminal comparison uses the same selected combined branch for both observers. Total adds each request's combined planning and any nominal terminal computation, retaining early refusals. Physics, image rendering, loading, transport, waiting and execution are separate.

| Group | Fixed planning | Combined planning | Reference nominal review | Optimized nominal review | Combined total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched | 129.2 / 205.5 | 154.3 / 474.1 | 131.1 / 151.7 | 114.3 / 133.4 | 252.8 / 503.0 |
| Appearance | 120.6 / 166.8 | 124.0 / 426.9 | 144.4 / 167.4 | 126.7 / 147.3 | 249.3 / 426.9 |
| Non-target | 29.9 / 35.1 | 30.5 / 34.7 | — | — | 30.5 / 34.7 |

Combined planning cost an extra 63.7 ms on average [48.3, 81.3] on matched requests and 39.0 ms [23.1, 56.3] on shifted requests. Nominal review saved 17.1 ms [16.5, 17.7] on the 127 matched observations and 18.7 ms [17.4, 20.0] on 103 shifted observations. The corresponding matched savings were 25.3 ms with both lenses moved and 15.7 ms with the common reference error. The two timing populations differ because a hold has no terminal observation.

Preparing the prior scene even when unused cost 12.1 ms median on matched observations. With this charge, eager nominal terminal review took 125.8 / 145.3 ms and total computation took 265.0 / 506.5 ms. Preparing only when needed was the better measured default for a single nominal review. None of these numbers establishes a control deadline.

## Two views of the same decision problem

The [replay commands](README.md#replay-a-selected-branch) preserve the exact inputs, traces and measurements.

* **Matched 166** changes the wrist from −0.25 to −0.75 rad on the same grip. The 30.42 mm final miss becomes a 1.29 mm hit. The camera reports 1.31 mm. The new transfer takes 924 ms longer.
* **Matched 131** starts from a hold. A passing alternate contact initially puts the handle 0.65 mm away. The disturbed release finishes 5.996 mm from the target. Nominal sensing measures 5.99 mm and reports outside. Under the coupled fault the same placement appears only 1.80 mm away and receives a false confirmation.

The evidence favors explicit grip and heading alternatives when orientation is unconstrained, a separate post-release measurement and retention of disputed observations for review. The coupled fault and planning cost are reasons to keep this software in offline testing.
