"""Builds a THROWAWAY random-weight ONNX model with the same interface as the real one
(input -> logits, features). It only exists to test the plumbing. It predicts nothing real.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(out: Path, labels=("normal", "pneumonia", "tb", "covid"), k=16, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    c = len(labels)
    conv_w = rng.normal(0, 0.05, (k, 3, 32, 32)).astype(np.float32)
    conv_b = rng.normal(0, 0.1, (k,)).astype(np.float32)
    fc_w = rng.normal(0, 0.15, (c, k)).astype(np.float32)
    fc_b = np.zeros((c,), np.float32)
    nodes = [
        helper.make_node("Conv", ["input", "cw", "cb"], ["conv"], kernel_shape=[32, 32], strides=[32, 32]),
        helper.make_node("Relu", ["conv"], ["features"]),
        helper.make_node("GlobalAveragePool", ["features"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "fw", "fb"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, c]),
         helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, k, 7, 7])],
        [numpy_helper.from_array(conv_w, "cw"), numpy_helper.from_array(conv_b, "cb"),
         numpy_helper.from_array(fc_w, "fw"), numpy_helper.from_array(fc_b, "fb")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out / "model.onnx"))
    np.save(out / "cam_weights.npy", fc_w)
    (out / "labels.json").write_text(json.dumps({"labels": list(labels), "temperature": 1.0,
                                                  "img_size": 224, "version": "TEST-RANDOM"}))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
