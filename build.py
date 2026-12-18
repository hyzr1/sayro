"""Build the three-step mixed INT4 decoder from the pinned ONNX export."""

import onnx
import numpy as np
from onnx import numpy_helper as nh, helper as h


def make(bits, steps, output="models/three.onnx"):
    m = onnx.load("models/conditional_decoder.onnx")
    g = m.graph
    D = {w.name: w for w in g.initializer}
    P = {n.output[0]: n for n in g.node}
    if steps < 10:
        A = [
            next(n for n in g.node if n.name == "/Add_" + str(5 + 3 * i))
            for i in range(10)
        ]
        C = [D[P[a.input[1]].input[0]] for a in A]
        # Merge adjacent time intervals. Keep the estimator at each left endpoint.
        starts = {2: [0, 2], 3: [0, 2, 4], 4: [0, 2, 4, 6], 5: [0, 2, 4, 6, 8]}[
            steps
        ] + [10]
        for i, stop in zip(starts, starts[1:]):
            end = stop - 1
            C[i].CopyFrom(
                nh.from_array(sum(nh.to_array(c) for c in C[i : end + 1]), C[i].name)
            )
            A[end].input[0] = A[i].input[0]
            A[end].input[1] = A[i].input[1]
    if bits:
        if not any(x.domain == "com.microsoft" for x in m.opset_import):
            m.opset_import.append(h.make_opsetid("com.microsoft", 1))
        for n in g.node:
            if n.op_type != "MatMul" or n.input[1] not in D:
                continue
            key = n.input[1]
            k, b = D[key].dims
            if k % 32:
                continue
            if key + "q" not in D:
                x = nh.to_array(D[key]).T.reshape(b, k // 32, 32)
                mid = 1 << (bits - 1)
                scale = np.maximum(
                    np.maximum(x.max(-1) / (mid - 1), -x.min(-1) / mid), 1e-10
                ).astype("f")
                q = np.clip(
                    np.rint(x / scale[:, :, None]) + mid, 0, 2 * mid - 1
                ).astype("uint8")
                r = 8 // bits
                packed = sum(q[:, :, i::r] << (i * bits) for i in range(r))
                D[key + "q"] = nh.from_array(packed, key + "q")
                D[key + "s"] = nh.from_array(scale.flatten(), key + "s")
            n.CopyFrom(
                h.make_node(
                    "MatMulNBits",
                    [n.input[0], key + "q", key + "s"],
                    list(n.output),
                    name=n.name,
                    domain="com.microsoft",
                    K=k,
                    N=b,
                    bits=bits,
                    block_size=32,
                )
            )
    needed = {x.name for x in g.output}
    keep = []
    for n in reversed(g.node):
        if needed.intersection(n.output):
            keep.append(n)
            needed.update(n.input)
    del g.node[:]
    g.node.extend(reversed(keep))
    del g.initializer[:]
    g.initializer.extend(w for key, w in D.items() if key in needed)
    del g.value_info[:]
    print("matmuls", sum(n.op_type == "MatMulNBits" for n in g.node), flush=True)

    onnx.checker.check_model(m)
    onnx.save(m, output)


if __name__ == "__main__":
    make(4, 3)
