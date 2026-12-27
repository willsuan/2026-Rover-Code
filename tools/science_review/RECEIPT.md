# Link an archived visit to a review

The optional receipt identifies one revision of an existing [inert landscape visit](../../ros2_ws/src/rover_replay/README.md#inert-landscape-records). Keep it outside the archive. It can help a reviewer find the original visit. It cannot establish which physical sample or cache was present, collection depth, shared acquisition time, instrument quality or scientific validity.

## Export one receipt

Use the [Python 3.11 offline environment](../offline/README.md#short-laptop-check) from the repository root. The exporter loads the local replay and perception modules directly. It uses no running ROS graph, device or network.

```sh
python -B tools/science_review/receipt.py /path/to/archive virtual-789 station-1 --revision 1
```

Supply the archive directory containing `runs/` and `assets/`, the exact run and site, and one explicit revision. To try a synthetic example and save its JSON for import, use a fresh directory.

```sh
work="$(mktemp -d)"
PYTHONPATH="$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception" \
  python -B -m rover_replay site demo "$work/demo" --seed 789 --calibrated &&
python -B tools/science_review/receipt.py "$work/demo/archive" virtual-789 station-1 \
  --revision 1 > "$work/visit.json" &&
printf '%s\n' "$work/visit.json"
```

## What the check covers

The exporter uses [archive.read](../../ros2_ws/src/rover_replay/rover_replay/site/archive.py) to check the published manifest, claims, source metadata and stored bytes. It prints a single `rover-site-receipt-v1` JSON object containing `schema`, `run`, `site`, `revision`, `epoch`, `subject`, `fingerprint` and `flags`. The fingerprint comes from the visit manifest. The subject describes the archive's inert reference. Both integers must be positive and safe to represent exactly in a browser.

Exit 0 means a receipt was exported. A valid archive may still carry missing or questionable evidence. Preserve every flag. An empty list only describes the recorded landscape checks. A failed lookup, damaged record or unsupported value produces a nonzero exit and no receipt on standard output.

A standalone JSON file can be edited. To verify a received copy, rerun the command on the trusted archive and compare the entire result. Keep any association to a separate instrument file explicit and independently reviewable.

## Test

```sh
python -B -m pytest -q -p no:cacheprovider tools/science_review/tests/test_receipt.py
```

The tests use temporary, synthetic visits. They check that exact revisions retain warning flags, repeated exports leave archive bytes and modification times unchanged, and invalid inputs or damaged records yield no receipt.
