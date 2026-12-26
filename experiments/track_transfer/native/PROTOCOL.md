# Fast forward a menu of commands

[Training and measurements](../README.md) · [Earlier simulation kernel](../../../tools/world_native/README.md)

Implement the same small three-seed residual **inference** on a CPU, without a training runtime in the forecast loop. Do not change controller authority. Use already admitted one-second histories, one per menu. Accept up to 128 sequences of one to twenty steps. Preserve the fitted saturation and delay, command filter, two observed embeddings per seed, GRU conventions, bounded corrections, mean-rate path and endpoint disagreement. The training-only latent head need not run. No history, intermediate state or input-dependent value may be shared between calls.

## Three potential savings

1. Evaluate the two fitted controls and integrate alongside the network. The filtered response is linear in its features after transport delay, so the individual feature filters can be replaced by a scalar recurrence per output channel. Feed the unclipped state into the next step. Clip only at the output.
2. Process byte-identical prefixes only once. Use lexicographic order on the bytes of the proposed double-precision command pairs. Equal suffixes alone do not imply equal state. Preserve the original order of all answers. Measure with and without this sharing.
3. Compare the ordinary activation with [the existing bounded rational approximation](../../../tools/world_native/motion.hpp). Do not silently switch precision or train new weights.

## Checks before reporting performance

- Use the frozen [selection](../selection.json). On development, nominal grass and gravel compare full two-second forecasts against the original PyTorch implementation, including the co-registered observed and frozen yaw-rate conditions. Also exercise the separately trained gyro and command model and truncated proposals. Test unfamiliar menus and malformed inputs. Retain failures.
- Limit discrepancies against the eager model to 10 micrometres of horizontal position, 10 microradians of wrapped heading and 10 micrometres of final seed disagreement. Require exact equivalence between sharing and unshared evaluation within each native math implementation. Check the count of distinct prefixes against an independent reference. These are implementation regression tolerances. A vehicle does not have micrometre accuracy.
- Report one, seven and 48 candidates. Include recorded proposals from the original timing population, intentionally shared branching alternatives and a control with unique first steps. The latter two are synthetic timing inputs. Only the recorded command corresponding to the actual start has a measured execution. Compare the original teacher ensemble, conventional saturated control and native readers on the same warmed single-thread host with both shuffled and reversed orders. Include all preparation from an admitted numerical request to the returned paths, including computation of ensemble disagreement for learned models. Exclude dataset decoding, admission and model construction. Record medians, p95 and maxima. No execution time guarantee.
