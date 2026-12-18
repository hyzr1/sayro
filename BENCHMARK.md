# Benchmark

Roadmap P0. `bench.py` runs the 30 prompts in [benchmarks/prompts.jsonl](benchmarks/prompts.jsonl) and writes one JSONL file. `compare.py` checks a candidate against the control and exits 1 on a regression. Keep the three-step build as the control.

## One command on the GPU

Install the CUDA build as in the README, close games and other GPU programs, then:

~~~sh
python gpu_run.py --quick   # a few minutes: checks the setup on 3 prompts
python gpu_run.py           # everything: 25 minutes on an RTX 3060
~~~

`gpu_run.py` checks Python, onnxruntime-gpu, the driver and a real CUDA session, downloads and builds the models if needed, then runs the token-loop A/B and `compare.py` (P1), `stream_bench.py` (P2) and `speculative.py study` (P4). A failing step is logged and the run carries on. It writes `results/gpu-run-<time>/` with `SUMMARY.md`, the raw JSONL, the environment and a full log, and zips that folder to send back. `--no-audio` leaves the streaming clips out.

## Run

Set up as in the README, then run each configuration on the same machine with nothing else on the GPU.

~~~sh
python bench.py --cuda --reference voice.wav --reference-id quiet-v1 --label control --output results/control.jsonl
# make your change, then
python bench.py --cuda --reference voice.wav --reference-id quiet-v1 --label candidate --output results/candidate.jsonl
python compare.py results/control.jsonl results/candidate.jsonl
~~~

Each prompt gets one warmup and three timed runs by default (`--warmup`, `--runs`), then three decoder-only runs on fixed tokens (`--decoder-runs`). For a quick check use `--limit 5` or `--only price-02 name-03`. The run exits 1 if any output fails a check, unless you pass `--allow-failures`.

For P1 (faster token generation), add `--min-generation-gain 0.25` to require the roadmap's 25% drop in median generation time.

## What is logged

| Record | Contents |
| --- | --- |
| `meta` | Label, git commit, CPU, GPU and driver, Python, ONNX Runtime and providers, decoder, seed, exaggeration, temperature, reference ID and hash, prompt file hash |
| `cold` | Model load, reference encoding and first synthesis in a fresh process |
| `run` | Per take: tokens and token hash, generation, decoder and total time, audio length, real-time factor, tokens/s, checks |
| `decoder_fixed` | Decoder time on the same tokens repeated, which isolates decoder changes from sampling |
| `vram` | Peak GPU memory from `nvidia-smi` sampling (device-wide, so a shared GPU inflates it) |
| `summary` | Warm p50/p95/mean of each timing, tokens/s, real-time factor, cold start, peak VRAM, failures |

Only successful timed runs count toward timings. The reference path is never logged, only `--reference-id` and a hash prefix.

## Checks

A take fails on non-finite, empty or silent output, a sample rate other than 24 kHz, the token limit, or a speaking rate outside 1 to 6 spoken units per second. A unit is a word or a digit. A rate that is too fast suggests truncation or dropped words. One that is too slow suggests a stall or babble. Ending loud (`abrupt_end`) and peaks over full scale are warnings that you should listen to.

These checks catch broken output, not bad delivery. Speed alone is not enough to merge. Run `--save-audio clips --telephone` on both builds and blind-score the clean and 8 kHz files as described in the roadmap. Each price, name and date prompt lists `key_terms`, so automatic transcription checks can be added later.

The same seed should give the same tokens on every run. The summary lists prompts where it didn't. `compare.py` reports how many prompts produced identical tokens in both builds. A pure speed change should keep that at 30/30 unless kernel numerics changed.

## P1: token loop A/B

`--generator reference` (the default) is the original loop, which passes the KV cache through host memory on every token. `--generator bound` keeps the cache and the token embeddings on the execution device with ONNX Runtime I/O binding. Both produce identical tokens for the same seed. `tests/test_engine_smoke.py` checks this, and `compare.py` reports it.

`gpu_run.py` runs both, or by hand:

~~~sh
python bench.py --cuda --generator reference --label control --output results/control.jsonl
python bench.py --cuda --generator bound --label bound --output results/bound.jsonl
python compare.py results/control.jsonl results/bound.jsonl --min-generation-gain 0.25
~~~

**RTX 3060 12 GB, onnxruntime-gpu 1.23.2, 30 prompts, 3 timed runs each:**

| | reference | bound |
| --- | --- | --- |
| generation p50 / p95 | 1.50 s / 2.31 s | 2.68 s / 4.35 s |
| tokens/s p50 | 68.6 | 38.6 |
| decoder p50 | 0.39 s | 0.40 s |
| total p50 | 1.89 s | 3.07 s |
| real-time factor p50 | 0.46 | 0.75 |
| peak VRAM (whole GPU) | 3.0 GB | 3.0 GB |

All 180 runs passed and 30/30 prompts gave identical tokens, but **the bound loop is 78% slower, so P1's 25% target is not met.** Profiling shows why: all 30 `GroupQueryAttention` nodes run on the CPU while the rest of the model runs on the GPU. Keeping the cache on the GPU then adds a copy each way per layer on every token.

**Next step for P1:** ONNX Runtime 1.23's CUDA attention kernel ran only when given 16-bit floats and separate q, k and v. A prototype graph that splits q/k/v and casts only the attention and cache to fp16 moved all 30 nodes to the GPU. With the cache kept there, a step took about 8.3 ms instead of 10.3 ms (random inputs, 80 steps, three alternating runs), with the same top token as the original on every step. That is about 19% faster per step. It is not in this repo yet, and has not been tested on real speech.

On a Ryzen 5 3600XT CPU, the two loops tie: in an interleaved A/B run in one process they took 21.5 and 22.6 ms per token (median). Model compute is 97% of CPU generation time, and 6 threads were no faster than 4.

## Decoder A/B on identical tokens

`--save-tokens tokens.npz` stores the first good take's tokens for each prompt. This is the cached-token comparison that [VOICE_EXPERIMENTS.md](VOICE_EXPERIMENTS.md) asks for: decode the same tokens with `Engine("full")` and `Engine("three")` to compare decoders alone.

## Tests

~~~sh
python -m pip install -r requirements-dev.txt
python -m pytest
~~~

`tests/test_bench.py` needs no models. `tests/test_engine_smoke.py` runs a short CPU synthesis once `download.py` and `build.py` have been run, and is skipped otherwise.
