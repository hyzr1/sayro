import onnx, numpy as np
from onnx import numpy_helper, helper
from build import make

make(0, 3, "models/full3.onnx")
m = onnx.load("models/full3.onnx")
nodes = []
for w in m.graph.initializer:
    if w.data_type != 1 or np.prod(w.dims) < 512:
        continue
    x = numpy_helper.to_array(w)
    if abs(x).max() > 65504:
        continue
    n = w.name
    w.CopyFrom(numpy_helper.from_array(x.astype("float16"), n + "_half"))
    nodes.append(helper.make_node("Cast", [w.name], [n], to=1))
old = list(m.graph.node)
del m.graph.node[:]
m.graph.node.extend(nodes + old)
onnx.save(m, "models/half3.onnx")
