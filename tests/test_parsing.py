import numpy as np
import pytest

from edgebench.evaluate import decode, split_outputs
from edgebench.latency import parse_trtexec, summarize
from edgebench.power import parse_tegrastats_line
from edgebench.report import END, START, table, update_readme

TRTEXEC_SAMPLE = """
[11/29/2026-10:00:00] [I] === Performance summary ===
[11/29/2026-10:00:00] [I] Throughput: 412.583 qps
[11/29/2026-10:00:00] [I] Latency: min = 2.31934 ms, max = 3.90625 ms, mean = 2.42041 ms, median = 2.41113 ms, percentile(90%) = 2.4502 ms, percentile(95%) = 2.46875 ms, percentile(99%) = 2.6084 ms
[11/29/2026-10:00:00] [I] GPU Compute Time: min = 2.2041 ms, max = 3.7959 ms, mean = 2.30225 ms, median = 2.29297 ms, percentile(90%) = 2.33008 ms, percentile(95%) = 2.34961 ms, percentile(99%) = 2.48438 ms
"""


def test_parse_trtexec():
    r = parse_trtexec(TRTEXEC_SAMPLE)
    assert r["p50_ms"] == pytest.approx(2.41113)
    assert r["p95_ms"] == pytest.approx(2.46875)
    assert r["fps"] == pytest.approx(412.583)
    assert r["gpu_compute_p50_ms"] == pytest.approx(2.29297)


def test_parse_trtexec_rejects_garbage():
    with pytest.raises(ValueError):
        parse_trtexec("no summary here")


def test_tegrastats_rails():
    orin = "RAM 2800/7620MB CPU [5%@729] VDD_IN 5123mW/5100mW VDD_CPU_GPU_CV 812mW/800mW"
    nano = "RAM 1500/3964MB POM_5V_IN 4321/4300 POM_5V_GPU 1200/1100"  # old format has no 'mW'
    xavier = "RAM 1/1MB POM_5V_IN 6012mW/6000mW"
    assert parse_tegrastats_line(orin) == pytest.approx(5.123)
    assert parse_tegrastats_line(xavier) == pytest.approx(6.012)
    assert parse_tegrastats_line(nano) is None  # documented limitation, see docs/DEVICES.md


def test_cpu_name():
    from edgebench.env import cpu_name

    x86 = "processor\t: 0\ncpu family\t: 25\nmodel\t\t: 117\nmodel name\t: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics\n"
    pi5 = "processor\t: 0\nBogoMIPS\t: 108.00\n\nRevision\t: d04170\nModel\t\t: Raspberry Pi 5 Model B Rev 1.0\n"
    assert cpu_name(x86) == "AMD Ryzen 7 8845HS w/ Radeon 780M Graphics"
    assert cpu_name(pi5) == "Raspberry Pi 5 Model B Rev 1.0"


def test_summarize():
    s = summarize([10.0] * 99 + [20.0])
    assert s["p50_ms"] == 10.0
    assert s["max_ms"] == 20.0
    assert s["fps"] == pytest.approx(1000 / 10.1, rel=1e-3)


def test_decode_single_class_scales_boxes():
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    logits = np.array([[4.0, -9.0], [-9.0, -9.0]], dtype=np.float32)
    xywh, scores, cls = decode(boxes, logits, width=1000, height=500, single_class=True)
    assert len(scores) == 1  # the second query is below the score floor
    np.testing.assert_allclose(xywh[0], [400, 150, 200, 200], atol=1e-3)
    assert cls[0] == 0
    assert scores[0] == pytest.approx(1 / (1 + np.exp(-4.0)))


def test_decode_multi_class_topk():
    boxes = np.zeros((3, 4), dtype=np.float32)
    logits = np.full((3, 2), -20.0, dtype=np.float32)
    logits[2, 1] = 5.0
    logits[0, 0] = 3.0
    _, scores, cls = decode(boxes, logits, 10, 10, single_class=False, max_dets=2)
    assert list(cls) == [1, 0]
    assert scores[0] > scores[1]


def test_split_outputs_any_order():
    b = np.zeros((1, 300, 4))
    l = np.zeros((1, 300, 2))
    boxes, logits = split_outputs([l, b])
    assert boxes.shape == (300, 4) and logits.shape == (300, 2)


def test_report_table_and_readme(tmp_path):
    rows = [{
        "device": "RTX 4060 Laptop", "backend": "ort-trt", "precision": "fp16",
        "latency": {"p50_ms": 4.123, "p95_ms": 4.5, "fps": 240.0},
        "power": {"mean_w": 30.0, "mj_per_frame": 125.0, "scope": "GPU board only"},
        "accuracy": {"map50": 91.7},
    }, {
        "device": "Raspberry Pi 5 + Hailo-8", "backend": "hailort", "precision": "int8",
        "latency": {"p50_ms": None, "p95_ms": None, "fps": 100.0},
        "manual": True, "source": "hailortcli benchmark",
    }]
    t = table(rows)
    assert "| RTX 4060 Laptop | ort-trt | fp16 | 4.12 | 4.50 | 240.0 | 30.0 | 125.0 | 91.7 |" in t
    assert "[1] Raspberry Pi 5 + Hailo-8 / hailort: entered by hand" in t
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\noutro\n")
    update_readme(readme, t)
    text = readme.read_text()
    assert "old" not in text and "intro" in text and "outro" in text and "240.0" in text
