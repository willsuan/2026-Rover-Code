# Cost of a frozen video history

The [pinned model](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/b3c1679b7c34d3255ef3547f27c7b226aefab26f) loads 325,971,328 parameters. Only the vision encoder runs. Four actual simulated history frames, separated by 500 ms, are resized from 60 × 96 to a square. The 512 tokens form two temporal slices. Retain the mean, later minus earlier and left minus right, each with 1,024 channels. Always store the result in binary16. This is a short-history transfer test of V-JEPA 2. It does not load V-JEPA 2-AC or fine-tune a video transformer.

## Timings

Measured on the 6,144 fit and 1,024 development starts in one allocation of an A100 PCIe 40 GB. Batch size is 16. Encode time includes preprocessing, device work, pooling and copying the result back. Weight loading and file I/O outside that call are excluded. Cold and warm file caches differ.

| Compute | Encode, s | Clips/s | Peak device allocation, GiB | Load, s |
|---|---:|---:|---:|---:|
| FP32 | 169.79 | 42.2 | 1.67 | 96.86 |
| BF16 autocast | 35.26 | 203.3 | 1.50 | 11.97 |

Across the 1,024 development clips, the worst feature cosine for appearance, temporal contrast and lateral contrast was 0.99836, 0.99396 and 0.99824 respectively. Every vector had a defined angle. The largest absolute component change was 0.5513. Batch throughput and vector similarity cannot determine decision latency or show that every choice matches.

For a single-request comparison, take the first and last clip of each development shard in sequence, warm up on four, then time 64 calls, including the return to main memory. On an M4 using MPS and FP16 autocast, the two runs took 187.49 and 196.23 ms at the median, 190.17 and 201.84 ms at the 95th percentile. Both gave exactly the same binary16 features. Minimum cosine against the A100 FP32 subset exceeded 0.99993. Include separate costs for a downstream forecast, a sensor pipeline, and any scene checks. These are laptop and cluster measurements. No embedded computer was measured.

## Repeat

Use the [frozen input workflow](cluster/README.md), the local Torch and Transformers environment and a private directory containing the three original checkpoint files. Specify a new local timing file for each run. Omit `--model` and `--timing` for the CPU-only comparison of previously stored vectors.

```bash
source experiments/action_latents/cluster/runtime.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m action_latents.video_audit "$data/source" "$data/video-fp32" \
  "$data/video-bf16" "$out/features.json" --model "$checkpoint" \
  --device mps --precision fp16 --timing "$out/mac.json"
```

The optional `--verify` flag requires the same feature audit. Timings are always kept separately.

## Does lower precision preserve decisions?

After fixing the [two fits and the calibration](locks/evaluation.json), replay the original screens using BF16 features. Count changed decisions for one forward goal and for all five goals together. These are held results. The [independent recount](recount.py) checks all three selectors.

| Panel | Model | Admitted flags changed | Forward pick changed | All endpoint picks changed | All direct picks changed | All latent picks changed |
|---|---|---:|---:|---:|---:|---:|
| Nominal, 2,048 | Frozen | 2 | 4 | 12 | 14 | 13 |
| Nominal | Combined | 2 | 2 | 12 | 14 | 12 |
| Geometry, 1,024 | Frozen | 3 | 2 | 6 | 6 | 9 |
| Geometry | Combined | 2 | 1 | 6 | 6 | 5 |
| Lag and grip, 1,024 | Frozen | 4 | 2 | 11 | 22 | 16 |
| Lag and grip | Combined | 2 | 1 | 3 | 8 | 5 |

The nominal forward setting used 369 useful choices in FP32 and 366 in BF16 with the frozen encoder. The corresponding combined figures were 357 and 358. Both precisions selected zero strikes on the three panels with the strict screen. Across the panels the BF16 frozen variant added one hold and removed two. The BF16 combined variant removed three. Keep the original arithmetic when reproducing the study.

## Smaller inputs after selection

This separate sensitivity check uses the original **development set only**, scored with the now fixed calibration. A smaller input must have matching rotary positions. The [scale reader](video_size.py) resets the patch width in every encoder layer and checks the pooled layout. It runs one history at a time with FP16 weights rather than per-call weight casting. Two passes on the M4 ran the sizes in opposite orders. All 5,120 feature records repeated byte for byte. Library scheduling was shared with other processes. Count forward-goal changes versus A100 FP32 at 256 pixels with the same weights downstream.

| Side in pixels | Median ms, pass 1 / 2 | 95th percentile ms, pass 1 / 2 | Changed, frozen / combined | Frozen Brier | Combined Brier |
|---|---:|---:|---:|---:|---:|
| 256 | 160.0 / 157.5 | 170.7 / 160.3 | 0 / 0 | .02081 | .02123 |
| 192 | 96.2 / 96.6 | 98.5 / 103.6 | 14 / 42 | .02066 | .02213 |
| 128 | 48.7 / 49.3 | 50.4 / 76.4 | 14 / 25 | .02571 | .02188 |
| 96 | 39.2 / 38.1 | 43.2 / 44.0 | 11 / 28 | .02827 | .02390 |
| 64 | 35.7 / 35.1 | 41.4 / 40.8 | 17 / 32 | .02867 | .02240 |

The mixed 128-pixel version changed 127 of 5,120 endpoint choices across all goals. Reducing the grid changes the visual evidence and can affect calibration. At 256 pixels only one of the frozen direct actor's five-goal choices changed. A compact CPU model with the original inputs was much faster in this setup, even including its feature construction and final screen.

To reproduce the exploratory check use a local directory `$data` with the source, observation and both video caches, a folder `$models` containing the two fitted heads, and the original calibration file `$cut`. Use the identities in [the index](locks/evaluation.json) for `$video` and `$identity`.

```bash
python -m action_latents.video_size "$data/source" "$data/video-fp32" \
  "$checkpoint" "$out/scales" --timing "$out/first.json"
python -m action_latents.video_size "$data/source" "$data/video-fp32" \
  "$checkpoint" "$out/scales" --timing "$out/second.json" \
  --sides 64 96 128 192 256 --verify
python -m action_latents.size_decisions "$data" "$models" "$data" \
  "$out/scales" "$cut" "$out/decisions.json" --video "$video" --identity "$identity"
```
