"""End-to-end run of the latency CLI on a tiny generated ONNX model (CPU, plus GPU if available)."""

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

from edgebench import latency  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """1x3x64x64 -> conv 3x3 -> relu, with a dynamic batch dimension."""
    w = np.random.default_rng(0).standard_normal((8, 3, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "w"], ["c"], pads=[1, 1, 1, 1]),
         helper.make_node("Relu", ["c"], ["output"])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 64, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 8, 64, 64])],
        [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path_factory.mktemp("m") / "tiny.onnx"
    onnx.save(model, str(path))
    return str(path)


def test_cpu_run_writes_result(tiny_model, tmp_path):
    out = tmp_path / "r.json"
    r = latency.main(["--model", tiny_model, "--backend", "ort-cpu", "--label", "tiny",
                      "--warmup", "3", "--iters", "20", "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["latency"]["n"] == 20
    assert saved["latency"]["fps"] > 0
    assert saved["env"]["ort_providers_used"][0] == "CPUExecutionProvider"
    assert saved["env"]["input_shapes"]["input"] == [1, 3, 64, 64]
    assert r["power"] is None


def test_dynamic_shape_needs_batch_only(tiny_model):
    sess = latency.make_session(tiny_model, "ort-cpu", "fp32")
    feeds = latency.random_feeds(sess, batch=4)
    assert feeds["input"].shape == (4, 3, 64, 64)


def test_cpu_rejects_fp16(tiny_model):
    with pytest.raises(ValueError):
        latency.make_session(tiny_model, "ort-cpu", "fp16")


@pytest.mark.parametrize("backend,precision", [("ort-cuda", "fp32"), ("ort-trt", "fp16")])
def test_gpu_backends(tiny_model, tmp_path, backend, precision):
    try:
        latency.make_session(tiny_model, backend, precision, str(tmp_path / "cache"))
    except Exception as e:  # missing CUDA/TensorRT libraries -> not a failure of this code
        pytest.skip(f"{backend} unavailable here: {str(e).splitlines()[0][:120]}")
    r = latency.main(["--model", tiny_model, "--backend", backend, "--precision", precision,
                      "--label", "tiny", "--warmup", "5", "--iters", "30",
                      "--trt-cache", str(tmp_path / "cache")])
    assert r["latency"]["fps"] > 0
