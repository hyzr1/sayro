# Speculative decoding

Roadmap P4. In speculative decoding, a cheap draft model guesses the next k speech tokens. The full model then checks all k guesses in one pass, and speculative sampling keeps the guesses it would have made itself. Output quality is unchanged: the sampling maths guarantees the same output distribution. Speed depends on three numbers, which [speculative.py](speculative.py) measures before anything is built:

- **verify cost:** a full-model pass over k+1 tokens, relative to a one-token step
- **draft cost:** one draft step, relative to one full-model step
- **acceptance (alpha):** the expected chance a draft token is kept. It is computed with the same repetition penalty, top-k and temperature as generation.

~~~sh
python speculative.py build --layers 4 8 12 16 20
python speculative.py study --layers 4 8 12 16 20 --only casual-01 question-01 objection-01 price-02 name-03 date-01
~~~

## Drafts tried (no training)

- **Early exit L:** the first L of the 30 transformer layers, followed by the model's own final norm and output head. `build` cuts these from `language_model_q4.onnx` and reuses its weight file, so each draft is a small extra graph.
- **n-gram:** copy whatever followed the last matching pair of tokens earlier in the utterance.

## CPU results (Ryzen 5 3600XT, 6 prompts, 622 tokens)

Verify cost per pass, relative to one token: k=2 1.33×, k=3 1.52×, k=4 1.58×, k=6 1.95×, k=8 2.34×.

| draft | draft cost | acceptance | best expected speed |
| --- | --- | --- | --- |
| early exit, 4 layers | 0.15× | 0.04 | 0.70× (k=1) |
| early exit, 8 layers | 0.26× | 0.07 | 0.67× |
| early exit, 12 layers | 0.38× | 0.11 | 0.65× |
| early exit, 16 layers | 0.51× | 0.19 | 0.65× |
| early exit, 20 layers | 0.64× | 0.24 | 0.63× |
| n-gram | ~0 | 0.00 | 0.75× |

**Every untrained draft would slow generation down.** The intermediate layers are not trained to predict tokens, so even 20 layers agree with the full model only 24% of the time. Speech tokens almost never repeat, so n-gram lookup has nothing to copy.

## What a trained draft must reach

The tables show the acceptance needed to break even, and to reach 1.5×, by lookahead k.

| CPU | k=2 | k=3 | k=4 |
| --- | --- | --- | --- |
| draft cost 0.05× | 0.43 / 0.80 | 0.44 / 0.72 | 0.52 / 0.74 |
| draft cost 0.15× | 0.54 / 0.91 | 0.55 / 0.82 | 0.62 / 0.83 |

| RTX 3060 | k=3 | k=5 | k=7 |
| --- | --- | --- | --- |
| draft cost 0.05× | 0.73 / 1.00 | 0.70 / 0.87 | 0.68 / 0.83 |
| draft cost 0.13× | 0.79 / not possible | 0.75 / 0.92 | 0.74 / 0.88 |

The GPU rows use measured costs (30 prompts): a one-token step takes 16.2 ms, and a pass over 2 to 8 tokens costs a nearly flat **2.4× to 2.7×** one step. A 4-layer draft costs 0.13×. An earlier version of this page assumed 1.1× per pass, which was far too optimistic. Acceptance matches the CPU run (0.05 to 0.19 for 4 to 16 layers), and the best untrained option would run at 0.42× speed.

So on this GPU a distilled draft needs about **0.88 acceptance** for a 1.5× gain, against 0.19 for the best untrained cut measured there. The language model's attention currently runs on the CPU even with `--cuda` (see P1 in [BENCHMARK.md](BENCHMARK.md)). Moving it to the GPU will change these costs, so measure again after that.

## Recommendation

1. **Fix GPU attention first** (P1 in BENCHMARK.md), then rerun `python speculative.py study --cuda`. It takes about a minute and decides how good a draft must be.
2. **Distill a draft only if those numbers leave room.** At today's costs they don't. If they improve, train a 4- to 6-layer draft, or trained exit heads on the existing layers, to match the full model's token distribution. Distillation needs no recordings: the training data is the full model's own output on text, so it has no consent issue. It does need the PyTorch checkpoint and a GPU. Track acceptance with `study`.
3. **Defer RL** (adaptive compute), as the roadmap says. There is still no measured speed/quality tradeoff to optimize.

**Cheaper option:** a two-step decoder (`build.py` supports 2 steps) cuts decoder time, which matters most for the first streaming chunk. The roadmap allows it only if blind listening supports it, and the `listen.py` test is ready for that.
