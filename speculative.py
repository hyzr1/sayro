"""Speculative decoding feasibility study (roadmap P4).

Measures what decides whether speculative decoding can pay off, before building it:
  1. verify cost: one target pass over k new tokens, relative to a 1-token step
  2. draft acceptance: alpha = E[sum_x min(p(x), q(x))], the expected chance the
     target accepts a draft token under speculative sampling, computed with the
     same repetition penalty, top-k and temperature as generation
  3. draft cost relative to a target step
and combines them into an expected speedup per draft and lookahead k.

Drafts:
  early exit L: the first L of the 30 transformer layers plus the model's own final
      norm and output head, cut from language_model_q4.onnx (no training, shared weights)
  n-gram: copy what followed the last matching pair of tokens earlier in the utterance

    python speculative.py build --layers 4 8 12 16
    python speculative.py study --layers 4 8 12 16 --only casual-01 price-02
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import sayro_bench as sb

LAYERS = 30
MODELS = Path("models")


# ---------------------------------------------------------------- draft models


def build_early_exit(layers, models=MODELS):
    """Write models/draft_L{layers}.onnx, sharing the target's external weight file."""
    import onnx
    from onnx import helper

    if not 1 <= layers < LAYERS:
        raise ValueError(f"layers must be between 1 and {LAYERS - 1}")
    m = onnx.load(str(models / "language_model_q4.onnx"), load_external_data=False)
    g = m.graph
    final = next(n for n in g.node if n.name.endswith("final_norm_layernorm/SkipLayerNorm"))
    last = layers - 1
    exit_norm = helper.make_node(
        final.op_type,
        [f"/model/layers.{last}/post_attention_layernorm/output_3",
         f"/model/layers.{last}/mlp/down_proj/MatMul/output_0", *final.input[2:]],
        ["/draft/final_norm/output_0"],
        name="/draft/final_norm",
        domain=final.domain,
    )
    exit_norm.attribute.extend(final.attribute)
    head = next(n for n in g.node if n.name == "/lm_head/MatMul_Q4")
    head.input[0] = "/draft/final_norm/output_0"
    nodes = [n for n in g.node if n is not final]
    nodes.insert(nodes.index(head), exit_norm)

    keep_layer = lambda name: int(name.split(".")[1]) < layers  # noqa: E731
    outputs = [o for o in g.output if o.name == "logits" or keep_layer(o.name)]
    needed = {o.name for o in outputs}
    kept = []
    for n in reversed(nodes):
        if needed.intersection(n.output):
            kept.append(n)
            needed.update(n.input)
    del g.node[:]
    g.node.extend(reversed(kept))
    del g.output[:]
    g.output.extend(outputs)
    inputs = [i for i in g.input if i.name in needed]
    del g.input[:]
    g.input.extend(inputs)
    initializers = [i for i in g.initializer if i.name in needed]
    del g.initializer[:]
    g.initializer.extend(initializers)
    path = models / f"draft_L{layers}.onnx"
    onnx.save(m, str(path))  # initializers still point at language_model_q4.onnx_data
    return path


# ---------------------------------------------------------------- sampling


def processed(z, seen, temperature, top_k=32, penalty=1.2):
    """Generation's sampling distribution over the vocabulary, as a dense vector."""
    z = np.array(z, np.float64)
    zs = z[seen]
    z[seen] = np.where(zs < 0, zs * penalty, zs / penalty)
    top = np.argpartition(z, -top_k)[-top_k:]
    p = np.zeros_like(z)
    w = np.exp((z[top] - z[top].max()) / temperature)
    p[top] = w / w.sum()
    return p


def acceptance(p, q):
    """Probability a token drawn from q is accepted when the target distribution is p."""
    return float(np.minimum(p, q).sum())


def ngram_guess(history, n=2):
    """Token that followed the most recent earlier occurrence of the last n tokens."""
    if len(history) < n + 1:
        return None
    tail = history[-n:]
    for i in range(len(history) - n - 1, -1, -1):
        if history[i : i + n] == tail:
            return history[i + n]
    return None


def expected_speedup(alpha, k, draft_cost, verify_cost):
    """Tokens per target-step time with lookahead k, versus one token per step.

    alpha: mean acceptance; draft_cost: one draft step / one target step;
    verify_cost: one target pass over k+1 tokens / one target step.
    """
    if alpha >= 1:
        tokens = k + 1
    else:
        tokens = (1 - alpha ** (k + 1)) / (1 - alpha)
    return tokens / (k * draft_cost + verify_cost)


# ---------------------------------------------------------------- measurement


class Forward:
    """Run a language model (target or draft) over embeddings with a numpy KV cache."""

    def __init__(self, session):
        self.s = session
        self.past = [i.name for i in session.get_inputs() if "past" in i.name]
        self.reset()

    def reset(self):
        self.cache = {name: np.zeros((1, 16, 0, 64), "f") for name in self.past}
        self.n = 0

    def run(self, x):
        self.n += x.shape[1]
        y, *kv = self.s.run(None, dict(inputs_embeds=x, attention_mask=np.ones((1, self.n), np.int64), **self.cache))
        self.cache = {name.replace("present.", "past_key_values."): v
                      for name, v in zip([o.name for o in self.s.get_outputs()][1:], kv)}
        return y[0]

    def snapshot(self):
        return dict(self.cache), self.n

    def restore(self, state):
        self.cache, self.n = dict(state[0]), state[1]


def embed(engine, ids, pos, exaggeration):
    return engine.emb.run(None, dict(input_ids=np.array([ids], np.int64), position_ids=np.array([pos], np.int64),
                                     exaggeration=np.array([exaggeration], "f")))[0]


def prefill(engine, model, text, exaggeration):
    from sayro_engine import START_TOKEN

    c = engine.cond[0]
    ids = engine.tok.encode(text).ids
    pos = np.where(np.array(ids) >= START_TOKEN, 0, np.arange(len(ids)) - 1).tolist()
    model.reset()
    return model.run(np.concatenate([c, embed(engine, ids, pos, exaggeration)], 1))[-1]


def forced_logits(engine, model, text, tokens, exaggeration):
    """Logits predicting tokens[0..n-1] and then the stop token, teacher-forced."""
    first = prefill(engine, model, text, exaggeration)
    rest = model.run(embed(engine, tokens, list(range(1, len(tokens) + 1)), exaggeration))
    return np.vstack([first[None], rest])


def time_call(fn, repeats=5):
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def study(args):
    import onnxruntime as ort
    import soundfile as sf

    from sayro_engine import START_TOKEN, STOP_TOKEN, Engine

    engine = Engine("three", args.cuda, threads=args.threads)
    reference, _ = sf.read(args.reference, dtype="float32")
    engine.condition(reference)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    providers = engine.providers
    target = Forward(engine.lm)
    drafts = {}
    for layers in args.layers:
        path = MODELS / f"draft_L{layers}.onnx"
        if not path.exists():
            build_early_exit(layers)
        drafts[layers] = Forward(ort.InferenceSession(str(path), options, providers=providers))

    prompts = sb.load_prompts(args.prompts)
    if args.only:
        prompts = [p for p in prompts if p["id"] in args.only]
    report = {"layers": args.layers, "prompts": [p["id"] for p in prompts], "cuda": args.cuda}

    # 1. Verify cost and draft step cost, at a context of about 100 speech tokens.
    sample = engine.generate(prompts[0]["text"], args.seed, args.exaggeration, args.temperature)
    context = sample[: min(100, len(sample) - 9)]

    def at_context(model):
        prefill(engine, model, prompts[0]["text"], args.exaggeration)
        model.run(embed(engine, context, list(range(1, len(context) + 1)), args.exaggeration))
        return model.snapshot()

    state = at_context(target)
    step = {}
    for k in (1, 2, 3, 4, 5, 6, 8):
        x = embed(engine, sample[len(context) : len(context) + k],
                  list(range(len(context) + 1, len(context) + k + 1)), args.exaggeration)

        def once():
            target.restore(state)
            target.run(x)

        step[k] = time_call(once)
    report["target_step_ms"] = round(step[1] * 1000, 2)
    report["verify_cost"] = {k: round(v / step[1], 3) for k, v in step.items()}
    print(f"target 1-token step {step[1] * 1000:.1f} ms; pass over k tokens costs "
          + ", ".join(f"k={k}: {v / step[1]:.2f}x" for k, v in step.items()))
    x1 = embed(engine, sample[len(context) : len(context) + 1], [len(context) + 1], args.exaggeration)
    report["draft_cost"] = {}
    for layers, model in drafts.items():
        dstate = at_context(model)

        def dstep():
            model.restore(dstate)
            model.run(x1)

        report["draft_cost"][layers] = round(time_call(dstep) / step[1], 3)
    print("draft step cost vs target: " + ", ".join(f"L{k}: {v:.2f}x" for k, v in report["draft_cost"].items()))

    # 2. Acceptance, teacher-forced on target-sampled utterances.
    alphas = {f"L{k}": [] for k in drafts}
    alphas["ngram"] = []
    greedy = {f"L{k}": [] for k in drafts}
    misses = 0
    for prompt in prompts:
        seed = prompt.get("seed", args.seed)
        tokens = engine.generate(prompt["text"], seed, args.exaggeration, args.temperature)
        target_logits = forced_logits(engine, target, prompt["text"], tokens, args.exaggeration)
        draft_logits = {k: forced_logits(engine, m, prompt["text"], tokens, args.exaggeration) for k, m in drafts.items()}
        full = tokens + [STOP_TOKEN]
        history = [START_TOKEN]
        for t, token in enumerate(full):
            seen = np.zeros(target_logits.shape[1], bool)
            seen[history] = True
            p = processed(target_logits[t], seen, args.temperature)
            misses += p[token] == 0
            for k, logits in draft_logits.items():
                q = processed(logits[t], seen, args.temperature)
                alphas[f"L{k}"].append(acceptance(p, q))
                greedy[f"L{k}"].append(int(np.argmax(q) == np.argmax(p)))
            guess = ngram_guess(history[1:])
            alphas["ngram"].append(float(p[guess]) if guess is not None else 0.0)
            history.append(token)
        print(f"{prompt['id']:13} {len(tokens):3} tokens  " + "  ".join(
            f"{name}={np.mean(v[-len(full):]):.2f}" for name, v in alphas.items()))
    report["sampled_token_outside_target_top_k"] = int(misses)
    report["alpha"] = {name: round(float(np.mean(v)), 3) for name, v in alphas.items()}
    report["greedy_match"] = {name: round(float(np.mean(v)), 3) for name, v in greedy.items()}

    # 3. Expected speedup.
    report["speedup"] = {}
    print("\nexpected speedup (tokens per unit of target-step time), by lookahead k:")
    for name, alpha in report["alpha"].items():
        cost = 0.0 if name == "ngram" else report["draft_cost"][int(name[1:])]
        row = {k: round(expected_speedup(alpha, k, cost, report["verify_cost"][k + 1]), 2)
               for k in (1, 2, 3, 4, 5) if k + 1 in report["verify_cost"]}
        report["speedup"][name] = row
        print(f"  {name:6} alpha={alpha:.2f}  " + "  ".join(f"k={k}: {v:.2f}x" for k, v in row.items()))
    if misses:
        print(f"warning: {misses} sampled tokens fell outside the forced target top-k; forced logits may not match")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1))
    print(f"\nwrote {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16])
    s = sub.add_parser("study")
    s.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16])
    s.add_argument("--prompts", default="benchmarks/prompts.jsonl")
    s.add_argument("--only", nargs="+")
    s.add_argument("--reference", default="models/default_voice.wav")
    s.add_argument("--cuda", action="store_true")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--seed", type=int, default=41)
    s.add_argument("--exaggeration", type=float, default=0.48)
    s.add_argument("--temperature", type=float, default=0.77)
    s.add_argument("--output", default="results/speculative.json")
    args = parser.parse_args()
    if args.command == "build":
        for layers in args.layers:
            print("wrote", build_early_exit(layers))
        return
    study(args)


if __name__ == "__main__":
    sys.exit(main())
