# A second route recovered arrivals

The [registered selector](GATE_PROTOCOL.md) chose between two complete preflight proposals from the same stereo pair. On 512 paired requests in C and D it reached **346 targets without a strike**, compared with 335 for the swept planner alone. Both recorded two strikes. Their identities changed. C/24 was removed and D/32 was added.

The learned rule passes the criterion for more simulation. **A benefit from learning the selector remains unproven.** The gain over simple fallback had a lower interval bound of zero, and choosing the lower wheel-distance demand produced two more arrivals than the learned choice. The permissive rule achieved the most arrivals at the cost of five additional strikes compared with the learned rule.

These are the same C and D roads as in the [original study](RESULTS.md). No trial is added to its denominator. The gate was frozen before either block or any of the four stress blocks was generated. The earlier 512 training requests yielded 386 departures, 286 contact-free arrivals and 12 non-tire strikes. The two logistic scores cannot be read as calibrated probabilities.

## Identical options and feedback

The two inputs are the earlier selected plan and the new swept candidate. On one road the same initial state, camera loss pattern, controller, actuator draws and terminal criteria apply to both. Each gate decision precedes any lookup of the completed drive. The shared controls see both proposals. The number in the last column counts selections of the earlier controller’s reference, including actual declines reversed. Position percentiles in millimetres use departures only. Every arrival rate uses all 512 requests.

| Method | Starts | Declines | Arrivals | Strikes | Unsettled | Arrival rate | Median mm | p95 mm | Earlier chosen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate alone | 365 | 147 | 335 | 2 | 12 | 65.43% | 30.65 | 81.04 | — |
| Selected alone | 414 | 98 | 317 | 7 | 40 | 61.91% | 38.21 | 225.19 | — |
| Fallback | 377 | 135 | 342 | 3 | 13 | 66.80% | 30.93 | 86.75 | 12 |
| Effort | 377 | 135 | 348 | 2 | 13 | 67.97% | 30.34 | 79.66 | 34 |
| Learned | 377 | 135 | 346 | 2 | 13 | 67.58% | 30.59 | 81.66 | 19 |
| Any departure | 430 | 82 | 354 | 7 | 30 | 69.14% | 33.21 | 224.70 | 65 |

All three restricted gates reversed the same 12 candidate refusals. Seven of those new starts succeeded, one struck and four otherwise failed. Effort changed another 22 choices where both routes departed, moving from 15 to 21 arrivals and from one strike to zero in those cases. Learned switched on seven shared departures, moving from two to six successes and removing one strike. Any departure reversed 65 refusals with 19 arrivals and five strikes.

## Paired changes

Each contrast is the first method minus the second in percentage points, with paired 95% bootstrap intervals. Counts track gains and losses separately. Recovered and forgone refer to success on one side and a declined start on the other.

| Contrast | Gains / losses | Arrival difference | Added / removed strikes | Strike difference | Recovered / forgone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned − candidate | 12 / 1 | +2.15 (+0.78 to +3.52) | 1 / 1 | 0.00 (−0.59 to +0.59) | 7 / 0 |
| Learned − selected | 48 / 19 | +5.66 (+2.54 to +8.79) | 1 / 6 | −0.98 (−2.15 to 0.00) | 15 / 12 |
| Learned − fallback | 5 / 1 | +0.78 (0.00 to +1.76) | 0 / 1 | −0.20 (−0.59 to 0.00) | 0 / 0 |
| Learned − effort | 0 / 2 | −0.39 (−0.98 to 0.00) | 0 / 0 | 0.00 (0.00 to 0.00) | 0 / 0 |
| Learned − any departure | 5 / 13 | −1.56 (−3.12 to 0.00) | 0 / 5 | −0.98 (−1.95 to −0.20) | 0 / 12 |
| Fallback − candidate | 7 / 0 | +1.37 (+0.39 to +2.34) | 1 / 0 | +0.20 (0.00 to +0.59) | 7 / 0 |

A descriptive comparison added after seeing the controls gives effort minus candidate 13 gains and no losses, +2.54 points (+1.37 to +3.91). Versus fallback the effort change was +1.17 points (+0.39 to +2.34). Use the [lightweight environment](evidence/README.md#verify-from-the-table) to reproduce these extra comparisons.

```sh
python - <<'PY'
from swept_clearance import ledger
rows = ledger.read((ledger.HERE / ledger.CSV).read_bytes())
for reference in ("candidate", "fallback"):
    print(reference, ledger.comparison(rows["C"] + rows["D"], "effort", reference))
PY
```

## Where it failed

Each cell is **arrivals / strikes / declines**. All stress panels are separate. None contributes to the primary C+D interval.

| Block | Requests | Candidate | Selected | Fallback | Effort | Learned | Any departure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 256 | 165 / 2 / 77 | 157 / 4 / 56 | 170 / 2 / 70 | 174 / 1 / 70 | 172 / 1 / 70 | 177 / 5 / 45 |
| D | 256 | 170 / 0 / 70 | 160 / 3 / 42 | 172 / 1 / 65 | 174 / 1 / 65 | 174 / 1 / 65 | 177 / 2 / 37 |
| Changed mechanics | 128 | 76 / 2 / 37 | 78 / 4 / 28 | 80 / 2 / 33 | 78 / 3 / 33 | 80 / 2 / 33 | 83 / 3 / 23 |
| Uninterrupted | 128 | 116 / 0 / 9 | 122 / 0 / 3 | 117 / 0 / 8 | 117 / 0 / 8 | 117 / 0 / 8 | 122 / 0 / 3 |
| Bands | 64 | 12 / 0 / 26 | 8 / 5 / 21 | 12 / 1 / 25 | 11 / 1 / 25 | 11 / 1 / 25 | 12 / 4 / 17 |
| Weak optics | 64 | 7 / 1 / 50 | 2 / 2 / 58 | 7 / 1 / 49 | 7 / 1 / 49 | 7 / 1 / 49 | 7 / 1 / 49 |

* On C the learned choice gained eight arrivals against candidate and lost C/219. It replaced the strike on C/24 with a success. It kept the C/138 strike, where no block had been inferred.
* On D the same rule added four successes but released D/32 into a middle-left strike at 6,780 ms, 91.6 N. All three restricted gates had accepted the earlier route. On the physical map the parked shaft would have cleared the intended path by 152 mm. The actual execution reached the block.
* On changed mechanics effort gained four arrivals and lost two, adding a front-left strike on changed/16 at 4,652 ms, 621 N. The learned rule gained four without adding that strike. Both options already shared the changed/110 strike, and the learned rule kept changed/33.
* On the uninterrupted panel the learned choice restored only one of the six arrivals previously lost to refusal. On bands, effort and learned each lost the arrival on bands/19. Both also started on bands/27 after the candidate declined and introduced a new rear-right strike at 5,008 ms, 81 N. Under weak optics the learned rule changed no success or strike count.

The equal combined strike totals do not imply equal hazards. Keep the refusal checks and per-environment failure cases available when evaluating any further selection rule.

## How long did the extra choice take?

On C, warm up the planning code on eight stereo pairs, alternate both procedures, take the median of three passes on each of the 256 pairs and report **median / p95 milliseconds**. The gate shares stereo processing between both proposals. Ranking includes the extra geometry check, both fitted scores and all four choices. The [timing environment](RESULTS.md#full-preflight-timing) is the same as in the route study.

| Clock | Candidate alone | Both proposals | Ranking | Total with gate |
| --- | ---: | ---: | ---: | ---: |
| Elapsed | 38.17 / 55.96 | 49.53 / 68.46 | 0.56 / 1.27 | 50.30 / 69.41 |
| Thread CPU | 37.65 / 55.21 | 48.54 / 66.77 | 0.55 / 1.22 | 49.17 / 67.42 |

Computing the second proposal accounts for most of the added time. The [reproduction](README.md#compare-two-complete-routes) rechecks the decisions against the original paired records. Both scoring passes returned the same report with SHA-256 `08c038df065c5f5d96a506544d7bb47a05874a41d39ffd8d4c0c4aefe12a5bb1`.
