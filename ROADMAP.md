# Model roadmap

**Owner: model cofounder.** First PR should make latency and quality regressions visible. Keep the current three-step build as the control.

| Priority | Deliverable | Acceptance test |
| --- | --- | --- |
| P0 | Add a JSONL benchmark runner and regression tests | 30 prompts covering casual speech, questions, objections, prices, names and dates. Log hardware, runtime, seed, reference ID, cold start, warm p50/p95, tokens/s, decoder time, real-time factor and peak VRAM. Check finite 24 kHz output and truncation. |
| P1 | Reduce token generation time | Profile the current CPU round trips for logits and KV cache. Try CUDA I/O binding with device-resident cache. Compare identical prompts and seeds. Target 25% lower median generation time without higher p95 or increased transcription errors. |
| P2 | Stream the first playable phrase | Expose a cancellable PCM iterator. Compare phrase splitting against overlapping token windows. Measure from text arrival to first playable samples including buffering. Target warm p50 under 300 ms, p95 under 500 ms and uninterrupted playback. Test cancellation and listen for seams. |
| P3 | Improve conversational delivery | Collect authorized natural dialogue. Hold out entire sessions. Compare reference conditioning against a rank-16 T3 LoRA trained on the original PyTorch checkpoint. Freeze S3Gen. Merge, export and requantize before scoring. |
| P4 | Explore smaller models | Benchmark a draft model for speculative decoding, then distillation. Test fewer decoder steps only if blind listening supports it. Defer adaptive compute RL until there is a measured speed/quality tradeoff. |

## Review before merging

- Run control and candidate on the same machine with one warmup and at least three timed runs per prompt. Separate full synthesis from fixed-token decoding.
- Randomize listening order. Both founders score naturalness, identity, pronunciation and pauses on clean and 8 kHz telephone audio. Reject dropped words or changed prices and dates. Report disagreements and keep the control if uncertain.
- Attach aggregate results and reproduction commands to the PR. Keep private recordings, embeddings, transcripts, credentials and model binaries out of Git.

The application owner can build transcription, dialogue, interruption handling and telephony against the PCM interface while model work proceeds. Agree on 24 kHz mono PCM16 chunks and a cancellation signal first.
