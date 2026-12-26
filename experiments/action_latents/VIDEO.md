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
