# Benchmark

Roadmap P0. `bench.py` runs the 30 prompts in [benchmarks/prompts.jsonl](benchmarks/prompts.jsonl) and writes one JSONL file. `compare.py` checks a candidate against the control and exits 1 on a regression. Keep the three-step build as the control.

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

`--generator bound` (the default) keeps the language model's KV cache and the token embeddings on the execution device using ONNX Runtime I/O binding. Only the last row of logits comes back to the host each step. `--generator reference` is the original loop, which copies the whole cache (about 50 MB at 200 tokens) to the host and back on every token. Both produce identical tokens for the same seed. `tests/test_engine_smoke.py` checks this, and `compare.py` reports it.

Run both on the RTX 4070 in the same session:

~~~sh
python bench.py --cuda --generator reference --label control --output results/control.jsonl
python bench.py --cuda --generator bound --label bound --output results/bound.jsonl
python compare.py results/control.jsonl results/bound.jsonl --min-generation-gain 0.25
~~~

Expect 30/30 identical tokens. If they differ, CUDA kernel numerics changed, and the clips need a listen before the timing counts. If the bound loop fails on CUDA, use `--generator reference` and keep the error.

On a Ryzen 5 3600XT CPU, the two loops tie: in an interleaved A/B run in one process they took 21.5 and 22.6 ms per token (median). Model compute is 97% of CPU generation time, and 6 threads were no faster than 4. The gain is expected only where host-device copies dominate, which is the GPU, where the README's figure works out to 14 ms per token. That expectation is not measured yet.

## Decoder A/B on identical tokens

`--save-tokens tokens.npz` stores the first good take's tokens for each prompt. This is the cached-token comparison that [VOICE_EXPERIMENTS.md](VOICE_EXPERIMENTS.md) asks for: decode the same tokens with `Engine("full")` and `Engine("three")` to compare decoders alone.

## Tests

~~~sh
python -m pip install -r requirements-dev.txt
python -m pytest
~~~

`tests/test_bench.py` needs no models. `tests/test_engine_smoke.py` runs a short CPU synthesis once `download.py` and `build.py` have been run, and is skipped otherwise.
