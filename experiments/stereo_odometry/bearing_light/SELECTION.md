# More tracks do not guarantee a better turn

[Protocol](PROTOCOL.md) · [Online implementation](stream.py) · [Scoring](study.py)

**Plane failed the development thresholds.** The two best choices produced the same rotations. The declared order picks Plane without the retry history. Its cost dropped by 1.9% overall and 3.6% on altered streams. Both improvements are below the respective 5% and 10% targets. Stop at development. Keep the previous Joint as the control. No new forecasts or timing trials on sections 12 or 20 are reported here.

Shape is the normalized [angle loss](../distant/PROTOCOL.md) over connected segments. The first three columns come from the unmodified images on development sections. The next three come from altered recordings of the same trip on 22. The last column averages all six equally.

| Correction | 08 | 21 | 22 | Glare | Unequal | Veil | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 1.3244 | 1.3844 | 0.6584 | 1.1155 | 0.7520 | 0.9244 | 1.0265 |
| Joint | 0.5984 | 0.5829 | 0.4882 | 1.0605 | 0.6586 | 0.8315 | 0.7033 |
| Native | 0.5963 | 0.5834 | 0.5098 | 1.0601 | 0.6589 | 0.8313 | 0.7066 |
| Gain | 0.6187 | 0.5797 | 0.4819 | 1.0698 | 0.6594 | 0.7392 | 0.6914 |
| Warp | 0.6155 | 0.5789 | 0.5206 | 1.0661 | 0.6686 | 0.7833 | 0.7055 |
| Plane | 0.6012 | 0.5762 | 0.5057 | 1.0026 | 0.6894 | 0.7662 | **0.6902** |
| Bridge | 0.6012 | 0.5762 | 0.5057 | 1.0026 | 0.6894 | 0.7662 | **0.6902** |

Glare on 22 is the reason to keep absolute direction and trajectory scores separate. Plane enabled 48 of 70 angular updates versus 15 for Joint. Yet horizontal endpoint error **rose** from 1.248 to 1.601 m. The p95 bearing error rose from 1.182° to 1.440°. Under unequal exposures the shape score also worsened. Bridge tried 171 extra alignments over the six streams and recovered no older spans.

Ten consecutive opportunities in the latter part of 22 under glare had at most six eligible signed stereo seeds. Nine of the ten had at most one seed. A more permissive temporal alignment cannot create missing correspondences in the first exposure. Whether nearer terrain can help in these segments remains open.

## Development receipts

The model and evaluator were committed at `399e9be`. The development capture, scoring and selection were repeated with byte equality. The selection digest includes the locally built native module and can change with the compiler.

| Artifact | SHA-256 |
|---|---|
| Development forecasts | `3cdfd2d7dbe8822393c5f648e93823ffd85acf23262417dc3221b96dc33e3c2f` |
| Selection | `b20267f97e876c238e5537899d6f7af76533d7e8f0d77ad88fcade017f53b875` |
| Development report | `73f26b8f736ec8504e3a802368a621ce2861cb5aae9a1be32f6fde4c79dd77eb` |
