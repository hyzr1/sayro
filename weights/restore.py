"""Restore the learned decoder heads on the shared three-step ONNX base."""

import onnx
import numpy as np
from pathlib import Path
from onnx import helper as h, numpy_helper as nh

root = Path(__file__).resolve().parents[1]
d = root / "models"
weights = root / "weights"
out = "/Cast_464_output_0"
noise = "/Mul_5_output_0"
states = [noise, "/Sub_15_output_0", "/Sub_45_output_0", "/Transpose_1_output_0"]


def prune(g):
    needed = {x.name for x in g.output}
    keep = []
    for n in reversed(g.node):
        if needed.intersection(n.output):
            keep.append(n)
            needed.update(n.input)
    weights = [w for w in g.initializer if w.name in needed]
    del g.node[:]
    g.node.extend(reversed(keep))
    del g.initializer[:]
    g.initializer.extend(weights)
    del g.value_info[:]


def export(steps, w):
    m = onnx.load(str(d / "three.onnx"))
    g = m.graph
    names = states.copy()
    add = next(n for n in g.node if out in n.output)
    idx = list(g.node).index(add)
    if steps == 3:
        add.output[0] = "raw3"
        names.append("raw3")
        idx += 1
    else:
        g.node.remove(add)
    g.initializer.append(nh.from_array(w[-1].reshape(1, 80, 1), "bias_fit"))
    acc = "bias_fit"
    for j, name in enumerate(names):
        weight = "fit" + str(j)
        g.initializer.append(nh.from_array(w[j].reshape(1, 80, 1), weight))
        z = out if j == len(names) - 1 else "sum_fit" + str(j)
        g.node.insert(idx, h.make_node("Mul", [name, weight], [weight + "x"]))
        g.node.insert(idx + 1, h.make_node("Add", [acc, weight + "x"], [z]))
        idx += 2
        acc = z
    prune(g)
    onnx.checker.check_model(m)
    onnx.save(m, str(d / f"fit{steps}.onnx"))


def distilled():
    with np.load(weights / "distill.npz", allow_pickle=False) as ckpt:
        W, bias = ckpt["W"], ckpt["bias"]
    m = onnx.load(str(d / "three.onnx"))
    g = m.graph
    add = next(n for n in g.node if out in n.output)
    idx = list(g.node).index(add)
    g.node.remove(add)
    g.initializer.extend(
        [
            nh.from_array(W.T[:, :, None].astype("f"), "distillW"),
            nh.from_array(bias.astype("f"), "distillB"),
        ]
    )
    g.node.insert(idx, h.make_node("Concat", states, ["packed"], axis=1))
    g.node.insert(
        idx + 1,
        h.make_node(
            "Conv", ["packed", "distillW", "distillB"], [out], kernel_shape=[1]
        ),
    )
    prune(g)
    onnx.checker.check_model(m)
    onnx.save(m, str(d / "distill.onnx"))


if __name__ == "__main__":
    for k in (2, 3):
        export(k, np.load(weights / f"weights{k}.npy", allow_pickle=False))
    distilled()
