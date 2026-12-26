# How many drives missed only the goal distance?

A supplementary analysis of the [position](PROTOCOL.md), [velocity](VELOCITY.md) and [outage](hybrid/PROTOCOL.md) comparisons. Defined after the position results and before reading held velocity or outage outcomes. It cannot change a decision or choose an observer. It uses only the compact outcome rows. No new drive, threshold for approval or overlapping appearance sample enters the primary comparisons.

## Count each request once

Check the outcomes in the order below, assigning the first applicable label. The order is explanatory. It does not indicate which failure happened first in time or why it happened. Later conditions may also have failed.

1. The stationary survey refused departure.
2. A non-tire strike exceeded 1 N at any physical solve, even if unseen by the 20 ms latch.
3. A later hold occurred without a recorded strike.
4. The final 200 ms exceeded the linear or angular settling limit.
5. Final absolute heading error exceeded 0.08 rad.
6. Final position exceeded 80 mm with every other condition satisfied.
7. Arrival passed all checks.

Use each study's own primary requests in order. The position study has 256 combined roads. The later studies have 384 and 512 respectively over their two independent combined draws. Keep ordinary and every paired stress separately. Decompose disagreements with each reference in both directions by the losing controller's first applicable failure.

## How sensitive are the counts?

On the primary requests also count hypothetical arrivals if only the distance limit varied from 0 to 160 mm in 5 mm steps. Every other condition remains in force. Count disagreements that keep the **same winner** for every distance limit in the closed interval from 60 through 100 mm. This deliberately spans 25% on either side of the original radius. The winner must already qualify at 60 mm. The loser must still fail at 100 mm. Because each drive's eligibility is monotone, those two comparisons are sufficient.

At 80 mm use the recorded labels. The compact rows preserve every original threshold exactly. For all other test radii, allow half a micrometre of rounding on each recorded endpoint. A lower count requires success even at the largest possible distance. An upper count allows the smallest possible distance. Apply the same protection to unchanged disagreements. These are rounding bounds only. No new uncertainty test, policy ranking or decision follows from these diagnostics.

## Reproduce

From the repository root, set the [compact evidence environment](README.md#inspect-the-published-comparisons). Run each command once its corresponding study is released.

```bash
python -m precision_control.boundaries position
python -m precision_control.boundaries velocity
python -m precision_control.boundaries hybrid
```

The commands check the compact outcome rows and both `boundary.json` and `boundary.svg` in the corresponding evidence folder. Add `--source` followed by a complete external result directory and `--write` followed by a fresh output folder to generate new files. The JSON includes counts for each panel, both rounding bounds on every displayed radius, paired disagreement counts and links to the original comparison and CSV by digest. The graphic shows conservative counts for the main comparisons. Other controls remain in its terminal table.
