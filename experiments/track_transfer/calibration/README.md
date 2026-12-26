# Review delayed uncertainty on a recorded vehicle

[Results](RESULTS.md) · [Pre-replay design](PROTOCOL.md) · [Development](DEVELOPMENT.md) · [Original motion comparison](../README.md)

When a prediction misses, a monitor should adjust only after it can see the miss. [The monitor](monitor.py) accepts one forecast at a time, with a strict issue clock. It has a separate receipt call for a matching, trusted endpoint on the same clock. The label must refer to the exact original forecast. It cannot replace the earlier radius. Measurements that arrive exactly at issue wait until after that issue. Old forecasts expire after ten seconds. Discard invalid measurements. A new recording starts with a blank book.

For replay, [the delivery loop](replay.py) uses measured integer clocks. [The independent check](verify.py) builds an explicit set of all earlier eligible scores at **every** issue and recomputes the estimate. It also checks the evolving threshold from the beginning of each file. The estimator never receives target coordinates or scoring tables at issue. A real system would need to bind a trusted feedback source to the original proposal and reject mismatched execution. There is no vehicle interface here.

## Reproduce

Start with [the measured-motion directions](../README.md) through the independent audit. In the same Bash session, with the same environment, `data`, `home`, `work`, `key` and `score`, run the following. Use a fresh output for the first invocation. The included decision is tied to the exact published comparison. A different build should preserve its own two locks and report the difference.

```bash
set -eu
bands="$work/bands"
bandkey=43d750128d37f7ad5d241d71a4653b8facfe7c6ce07e03ed1b9f59f236172a5a
for flag in "" --verify
do
    python -m track_transfer.calibration.study development "$data" "$work/models" \
        "$work/evaluation" "$bands" --selection "$key" $flag
done
cmp "$bands/development.json" "$home/calibration/development.json"
for flag in "" --verify
do
    python -m track_transfer.calibration.study replay "$data" "$work/models" \
        "$work/evaluation" "$bands" --selection "$key" --comparison "$score" \
        --lock "$bandkey" $flag
done
```

`development.json` binds the scoring code and coefficients. `replay.json` contains the complete comparisons, masks, paired loss differences and the identity of `radii.npz`. That numeric archive stays local. It contains one array of counts and seven arrays of radii per site, fault and delivery treatment. Its keys follow `site-trial-treatment-method`. Durations are nanoseconds at the event boundary, metrics in saved reports use metres and tables use millimetres.

No fitting uses nominal grass or gravel. Feedback from prior windows in the same file updates the monitor during scoring. The proposal and motion estimates remain fixed. The paper links in the [design](PROTOCOL.md) give background. These implementations and the timing stress tests are specific to these records.
