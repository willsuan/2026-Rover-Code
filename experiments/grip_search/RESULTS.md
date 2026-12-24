# Extra sections recovered deliveries and exposed a placement error

[Preselected comparison](PROTOCOL.md) · [Reproduce](README.md) · [New landing experiment](../near_surface/PROTOCOL.md)

On 768 fresh synthetic scenes with low or thin obstacles, searching the measured handle more densely after a height veto completed **568 deliveries**, versus 478 using only the earlier coarse substitute. This is 90 gains and no losses, **+11.72 percentage points** with a paired 95% bootstrap interval of +9.51 to +14.06. The wider search introduced four additional contacts. Do not promote it to a default. The two approaches made different numbers of attempts. Refusal remains a failed delivery for this comparison.

| Decision | Proposed | Verified | Contacts | Grip losses |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 643 | 564 | 57 | 19 |
| Extra height veto | 450 | 431 | 2 | 15 |
| Coarse substitute | 507 | 478 | 2 | 23 |
| First additional option | 605 | 568 | 6 | 26 |
| Rank by balance | 605 | 574 | 6 | 21 |

Of 193 height warnings, 155 had a passing additional section. Of the 9,650 nominal requests across both views, 3,816 addressed an already tested measurement and 3,320 failed the original sweep. An additional 934 failed the height check, 501 lacked a cross section and three failed reciprocal observation. The remaining 1,076 were eligible. Ranking by balance added six deliveries relative to the first passing section, with a difference of +0.78 points (95% interval +0.26 to +1.43). Both options retained the same six contact cases.

**The failure occurred at the other end of the move.** All six new-search contacts involved the carried load between 5,936 and 6,368 ms. Five involved the head and one the stem. Both height-only contacts involved the head as well. All six were in the low group. The height detector at the fingers could not exclude a shallow obstruction under the load at release. In contrast, the earlier [576-scene experiment](../low_obstacles/RESULTS.md) recorded zero contacts after applying the same height veto. Those results did not generalize to these fresh fixtures.

## Separate challenges

| Decision | Standard verified / 432 | Standard contacts | Small verified / 288 | Small contacts | Small grip losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 306 | 0 | 121 | 138 | 0 |
| Extra height veto | 283 | 0 | 81 | 4 | 0 |
| Coarse substitute | 289 | 0 | 82 | 4 | 0 |
| First additional option | 304 | 0 | 237 | 13 | 7 |
| Rank by balance | 304 | 0 | 237 | 15 | 5 |

On small blocks, ten of the thirteen contacts for the first passing option involved the head, stem or handle near release. Three involved a finger pad at pickup. Ranking by balance gave three extra completions and lost three others in the same scenes. No method proposed any of the 432 negative tools. The study tests no perception of unrelated clutter elsewhere along the trajectory.

The [analysis](score.py) used 4,000 paired resamples of scenes. Recomputing all summary tables and bootstrap draws returned the same `grip-search.json` with SHA-256 `8411efb4912134d5c624cf3f327fa74936429139b58919e0d5ca76e24fae6ffa`.
