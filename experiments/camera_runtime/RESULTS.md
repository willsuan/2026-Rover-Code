# Carrying the measured camera pair through the decision saved CPU time

All four implementations agreed on all **216 synthetic records**. There were 168 distinct scenes and a second color treatment for the 48 small-block scenes. Every compared numeric array matched byte for byte. All grip records, banks, observed poses and four release choices per record matched. No new physical rollouts were required to compare the identical decisions.

In the [specified comparison](PROTOCOL.md), the single-pass implementation used **22.44 ms less CPU time per matched request** on average, with a paired 95% bootstrap interval of 18.83 to 25.85 ms saved. It was faster on 43 of the 48 matched inputs. Memoization alone and skipping unused model heads both had mixed results. The main saving came from carrying the admitted pair through the rest of the review.

## Single host thread, warm model

Medians and 95th percentiles in milliseconds. The final column gives paired mean CPU change and 95% interval over 4,000 start resamples. Negative changes are faster.

| Condition | Requests | Proposals | Nine exposures | Original CPU | Single CPU | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 48 | 28 | 18 | 127.5 / 203.7 | 107.7 / 177.9 | −22.44 [−25.85, −18.83] |
| Shifted | 48 | 35 | 0 | 117.3 / 161.9 | 90.9 / 137.0 | −23.53 [−25.41, −21.50] |
| Non-target | 24 | 0 | 0 | 27.2 / 31.2 | 27.5 / 30.7 | −0.20 [−0.64, 0.25] |
| Small blocks | 48 | 22 | 43 | 173.7 / 233.1 | 161.4 / 207.7 | −21.68 [−25.59, −17.64] |
| Paired color interference | 48 | 23 | 43 | 175.6 / 216.4 | 158.9 / 189.6 | −21.09 [−25.20, −16.72] |

Wall time measured from already decoded arrays to the projected decision. Capture, model loading, file handling, rendering, motion and scoring are excluded.

| Condition | Original | Memo | Color only | Single |
| --- | ---: | ---: | ---: | ---: |
| Matched | 129.5 / 206.1 | 141.1 / 208.3 | 136.7 / 208.4 | 108.8 / 180.1 |
| Shifted | 122.0 / 166.7 | 123.9 / 167.7 | 123.3 / 171.0 | 92.6 / 139.7 |
| Non-target | 27.6 / 32.0 | 27.5 / 30.3 | 28.6 / 30.0 | 28.0 / 31.2 |
| Small blocks | 175.6 / 235.4 | 174.2 / 234.9 | 173.2 / 223.6 | 163.2 / 209.8 |
| Paired color interference | 177.4 / 218.6 | 170.3 / 218.8 | 173.4 / 220.3 | 161.1 / 191.3 |

Non-targets typically exit before the repeated work, so the time saving largely disappears there. The complete deterministic report is [reproducible](README.md#recreate-the-comparison). Timings will vary. The CPU result supports using this implementation for offline comparison on the current reader. Any future change to calibration, sensor layout, abstention policy or model outputs warrants a new equivalence run. No device timings or real sensor agreement have been measured.
