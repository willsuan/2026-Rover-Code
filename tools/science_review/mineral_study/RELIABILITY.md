# When should a reference matcher decline?

**A class screen removed accepted errors on known samples by discarding many decisions. It still accepted ambiguous blends.** Keep this comparison exploratory. It examines measured [USGS mineral reflectance](https://www.usgs.gov/data/usgs-spectral-library-version-7-data) at 420–780 nm. The [original comparison](README.md) motivated this follow-up. Its results are unchanged.

[Fixed follow-up design](RELIABILITY_PLAN.md) · [All counts and thresholds](reliability_metrics.json) · [Code](reliability.py)

## Existing five folds

Base accepts risks up to the training 80th percentile. Strict uses the 40th percentile. Screened requires Base and a smoothed training success fraction of at least 80% for the proposed label, estimated from leave-one-specimen-out predictions. Matched uses a single risk cutoff chosen for the same training acceptance count as Screened. Test coverage can differ.

The first pair of counts in each row partitions accepted known specimens. The rest of the 69 known specimens were refused.

| Model | Rule | Correct | Wrong | Accepted outside / 41 | Accepted blends / 416 |
|---|---|---:|---:|---:|---:|
| Shape | Base | 48 | 10 | 11 | 193 |
| Shape | Strict | 30 | 0 | 1 | 32 |
| Shape | Screened | 38 | 0 | 2 | 112 |
| Shape | Matched | 38 | 3 | 4 | 69 |
| Ridge | Base | 43 | 10 | 14 | 203 |
| Ridge | Strict | 28 | 0 | 1 | 29 |
| Ridge | Screened | 37 | 0 | 4 | 139 |
| Ridge | Matched | 35 | 3 | 1 | 73 |

Both screened methods refused **every** alunite, kaolinite and montmorillonite specimen. For Shape, screening kept the same 38 correct answers as Matched and removed three errors, while accepting 43 more artificial blends. Strict refused more known groups but accepted far fewer blends.

## One disjoint instrument test

Remove all 16 Beckman training groups that also have known-label ASD queries. Fit and calibrate once per method on the remaining 53 Beckman specimens. The original ASD groups were already studied. A separate test adds 49 previously unscored outside groups from the same archive. Four lacked coverage, leaving 45 across 44 additional labels.

| Model | Rule | Correct | Wrong | Refused / 20 known | Accepted outside / 11 | Accepted additional / 45 |
|---|---|---:|---:|---:|---:|---:|
| Shape | Base | 7 | 7 | 6 | 6 | 19 |
| Shape | Strict | 4 | 0 | 16 | 0 | 0 |
| Shape | Screened | 6 | 0 | 14 | 0 | 2 |
| Shape | Matched | 6 | 2 | 12 | 1 | 7 |
| Ridge | Base | 10 | 6 | 4 | 9 | 16 |
| Ridge | Strict | 5 | 0 | 15 | 0 | 1 |
| Ridge | Screened | 4 | 0 | 16 | 0 | 0 |
| Ridge | Matched | 5 | 0 | 15 | 0 | 1 |

Screened Ridge retained only three jarosites and one hematite. Screened Shape also kept two muscovites but falsely accepted jadeite and uralite. On the four known groups without a matching Beckman ID anywhere in the selected collection, both screened methods returned three correct answers and one refusal. These small, selective counts cannot establish a field error rate or validate a new instrument.

From this directory with the [original archive variable](README.md#reproduce-locally) exported, run the following checks.

```bash
python3 -B reliability.py "$USGS_SPLIB07A" --verify reliability_metrics.json
python3 -B -m unittest -v test_study test_reliability
```
