# Held-out motion forecasts

**Use the 32-unit student for offline trajectory experiments on known conditions. Refit for each vehicle and surface. Keep the motion gate independent.** The compact model captures almost all of the committee's endpoint accuracy for one recurrent pass. The committee's conditional intervals miss the requested coverage. Neither is a collision model.

These are local results on the [Norlab DRIVE data](https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets), from three other platforms. The [authors](https://arxiv.org/abs/2309.10718) did not evaluate the models below. See the [protocol and commands](PROTOCOL.md) for attribution, input timing, exclusions and the experiment defined before testing.

## Two-second prediction

Six recordings contributed 1,740 training windows, 375 for model selection, 348 for error calibration and 633 for the final test. Another 108 were excluded near chronological boundaries. No nonzero command pairs repeated across partitions within a recording. A test window has a starting pair of measured wheel rates, 40 paired requests and a known recording context. Its reference is the released scan registration result. Wheel and pose observations after the start are withheld from inference.

Position is Euclidean error. Heading is absolute error modulo a full turn. Means weight recordings equally. The 95th percentiles pool windows. Lower is better in every column.

| Model | Mean m | Mean rad | p95 m | p95 rad |
| --- | ---: | ---: | ---: | ---: |
| Polynomial response | 0.3591 | 0.3182 | 1.244 | 1.096 |
| Matérn kernel, endpoint only | 0.3171 | 0.2665 | 1.089 | 1.027 |
| Three networks with reflection | 0.2985 | 0.2640 | 1.039 | 1.001 |
| Distilled network, 7,461 parameters | 0.3001 | 0.2631 | 1.057 | 0.981 |

The student's position error fell **16.4%** against the polynomial and **5.4%** against the kernel. Against the kernel, paired five-maneuver block resampling gives a 95% interval for the position difference of −2.76 to −0.65 cm. The heading interval spans −0.0126 to +0.0060 rad. The evidence for better heading than the kernel is inconclusive. Against the committee, the position interval spans −0.57 to +0.79 cm, which does not demonstrate equivalence. The resampling holds these six recordings fixed.

The student averaged 0.346 m / 0.274 rad on transition windows and 0.277 m / 0.258 rad in steady windows. The committee had a larger advantage at transitions. The simpler direct and lagged fits averaged 0.687 and 0.483 m. The bounded actuator model alone reached 0.361 m.

### Where it fails

Each entry gives mean metres / radians. The last column counts complete three-window maneuvers covered by the committee's conditional endpoint intervals for both quantities. A single miss fails the maneuver.

| Recording | Polynomial | Kernel | Committee | Student | Covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| HD2 snow | .166 / .319 | .154 / .265 | .145 / .264 | .144 / .267 | 38 / 41 |
| HD2 tile | .203 / .457 | .207 / .399 | .180 / .397 | .182 / .400 | 40 / 42 |
| Husky snow | .216 / .147 | .193 / .143 | .197 / .142 | .194 / .140 | 36 / 40 |
| Husky tile | .132 / .230 | .126 / .217 | .124 / .221 | .126 / .220 | 15 / 26 |
| Warthog gravel | .596 / .312 | .456 / .200 | .384 / .226 | .397 / .233 | 23 / 23 |
| Warthog ice | .842 / .444 | .767 / .375 | .762 / .334 | .758 / .318 | 34 / 39 |

* Warthog gravel gives the largest average position improvement against the kernel, but heading gets worse there. On Husky snow the kernel narrowly wins on distance. On ice the committee's 95th percentile is **3.75 m**, with a 4.94 m maximum. Examine the tails before using average results.
* Conditional coverage was 186/211 maneuvers (88.2%) against a 90% target, compared with 188/211 (89.1%) for the constant scale. Husky tile had only 14 calibration maneuvers. Conditional coverage dropped to 57.7% with a median 0.126 m position radius. On gravel the conditional radius reached a median 3.93 m. Neither pooled coverage nor high coverage with very wide intervals establishes useful confidence.
* Neither interval extends to the path between endpoints. The frequencies above give no assurance under new command patterns, changing soil or a change of rover. Use independent swept-volume, braking and loss-of-feedback checks.

## Changing surfaces

The [transfer experiment](README.md#how-quickly-can-the-model-adapt) pretrains six times, withholding each destination recording in turn. The test windows are the same. Each adaptation uses only the earliest specified number of training maneuvers on the destination. Include `--partition test` in the command to score this panel.

| Prefix groups | Local polynomial | Local kernel | From scratch | Decoder only | Full adaptation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | .398 / .413 | .380 / .393 | .391 / .378 | .376 / .377 | .367 / .375 |
| 24 | .355 / .323 | .346 / .284 | .340 / .289 | .323 / .299 | .341 / .282 |
| 48 | .357 / .320 | .331 / .277 | .333 / .288 | .325 / .296 | .324 / .274 |

With no destination data, keeping the other surface's network and calibration gave 0.603 m / 0.479 rad. With 24 local maneuvers (144 nominal seconds of usable data) full adaptation improved that to 0.341 m / 0.282 rad. Its position difference from the local kernel spans −2.74 to +2.28 cm in the paired analysis. Its interval against training from scratch spans −1.46 to +1.90 cm. **Local calibration matters. This test gives little reason to prefer full transfer over a good local fit.** Commands and actuator limits can also change across recordings. These are retrospective within-vehicle comparisons. None establishes a sample budget for the CU rover.

## Reproduction record

The evaluation at `64f0de1` produced a per-window archive with SHA-256 `1958479be1e0a7000d857ce97d4b90291d768f6fdfe4e277b2d07e5817c8ec9f`. The student's numeric weights have SHA-256 `916e8135fbf91f21821d908c7887ad71f66d81a76cb48ac5474eb0d4973b5d0e`. Keep the full model manifest with the weights. The calibration and feature order matter.

Two fresh executions of the six commands in the protocol produced byte-identical weights, manifests, learning curves, window errors and scores in the same CPU environment. The earlier development trial used an elementwise contraction for teacher forecasts. Changing that operation to a flattened matrix product changed floating-point rounding in the distillation targets. The student's development mean shifted from 19.57 to 19.60 cm. Reinstating the old contraction recovered the earlier weights exactly. Repeatability here requires the stated implementation and numerical environment.
