# Planning time on the development panel

These results cover the static local search only. They exclude the camera, image model, motion controller, simulator steps and transport. This laptop was running other CPU studies. The results are neither worst-case bounds nor measurements of the intended vehicle computer.

[Reproduction and scope](README.md#timing) · [Native sweep](../../tools/corridor_sweep/README.md) · [Timing method](runtime.py)

All 1,024 decisions agreed across the reference search, bounded search and bounded search with C++ footprint checks. A second run also reproduced the selections. The route offsets and scheduled references were identical. There were 520 retained routes, 312 detours and 192 declines.

| Subset | Reference median / p95 | Bounded median / p95 | Bounded + C++ median / p95 |
| --- | ---: | ---: | ---: |
| All | 14.31 / 22.09 ms | 0.89 / 20.31 ms | 0.70 / 16.02 ms |
| Retained | 10.80 / 15.23 ms | 0.37 / 0.76 ms | 0.26 / 0.58 ms |
| Detours | 17.09 / 23.20 ms | 15.17 / 20.73 ms | 11.29 / 17.22 ms |
| Declines | 18.02 / 24.04 ms | 16.40 / 23.65 ms | 11.71 / 17.91 ms |

A small shift in the proportion of retained routes can move the overall median substantially. The detour and decline times better describe the cost of searching. The largest optimized observation was 21.29 ms. That alone exceeds the residual lifetime for a five-frame sequence with 20 ms spacing under the provisional 100 ms acquisition rule. An operational system would need new independent evidence after planning and a measured stop envelope. Do not treat this offline result as proof of a timely departure.

The timing summary has SHA-256 `c7ca13321d61eed7d24437efd1299d15cfc59e843509b96a7d1d9e12f585eb35`.
