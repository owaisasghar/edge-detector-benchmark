# Edge Detector Benchmark

How fast, how power-hungry and how accurate is one drone-imagery detector once it leaves the
training GPU? This repository measures my
[aerial vehicle detector](https://github.com/owaisasghar/aerial-vehicle-detection-rfdetr)
(RF-DETR Small, 91.8% mAP@50 in PyTorch) across runtimes, precisions and devices, with the same
input, the same test set and scripts anyone can re-run.

> **Status:** latency and power measured on a laptop (RTX 4060 Laptop GPU, Ryzen 7 8845HS CPU).
> Accuracy (mAP) per runtime and Jetson / Hailo rows are still to come. Every number in the table
> is produced by the scripts in this repository; rows appear only once they have been measured.

**Headline so far:** TensorRT FP16 runs the detector at **3.3 ms per frame (298 FPS)** on a laptop
GPU, 3.7× faster than ONNX Runtime CUDA FP32 and with about 3.6× less GPU energy per frame. On one
real drone image the FP32 and FP16 ONNX models find the same 14 vehicles as PyTorch (box IoU ≥ 0.98);
the full-test-set mAP check is pending.

## Results

Batch 1, input 512 × 512 (the model's native resolution). Latency is inference only (see
[Method](#method)). mAP@50 is on the held-out test split from the model card (3,083 images).

<!-- results:start -->
| Device | Runtime | Precision | p50 latency (ms) | p95 latency (ms) | FPS | Power (W) | Energy (mJ/frame) | mAP@50 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| AMD Ryzen 7 8845HS w/ Radeon 780M Graphics | ort-cpu | fp32 | 123.61 | 126.75 | 8.1 | – | – | – |
| RTX 4060 Laptop | ort-cuda | fp16 | 8.87 | 9.57 | 111.7 | 49.5 | 443.0 | – |
| RTX 4060 Laptop | ort-cuda | fp32 | 12.27 | 12.62 | 81.3 | 47.4 | 583.6 | – |
| RTX 4060 Laptop | ort-trt | fp16 | 3.33 | 3.48 | 298.2 | 48.5 | 162.5 | – |
| RTX 4060 Laptop | ort-trt | fp32 | 9.68 | 9.94 | 103.3 | 48.8 | 472.8 | – |

Power covers: GPU board only. Compare energy only between rows with the same scope.
<!-- results:end -->

## Questions this answers

1. How much faster is TensorRT FP16 than ONNX Runtime CUDA FP32 on the same GPU, and what does it cost in mAP?
2. Does INT8 still detect small vehicles from 100 m up, or does the accuracy drop make it unusable?
3. What frame rate and energy per frame does a Jetson reach, compared with a laptop GPU?
4. Which steps of the export can break the model silently? (The FP32 parity check below catches them.)

## Quick start (laptop or desktop with an NVIDIA GPU)

```bash
python -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt            # benchmark + evaluation
pip install -r requirements-export.txt     # only on the machine that exports the ONNX

# 1. Export: downloads the checkpoint from Hugging Face, checks its SHA-256, writes models/
python -m edgebench.export_onnx --out models --fp16-copy

# 2. FP32 parity check: the ONNX must match PyTorch before anything else is measured
python -m edgebench.evaluate --model models/rfdetr_small_aerial.onnx \
    --images data/test/images --ann data/test/_annotations.coco.json --backend ort-cuda

# 3. Latency and power for each runtime
scripts/run_gpu.sh models/rfdetr_small_aerial.onnx "RTX 4060 Laptop"

# 4. Table
python -m edgebench.report --readme README.md
```

The test split is not redistributed (the source datasets have their own terms). Rebuild it with
the dataset scripts in the [detector repository](https://github.com/owaisasghar/aerial-vehicle-detection-rfdetr#rebuilding-the-dataset-and-training).

Jetson, Raspberry Pi 5 + Hailo-8 and CPU-only devices: see [docs/DEVICES.md](docs/DEVICES.md).

## Method

**What is timed.** One inference call per iteration on a fixed input, batch 1, after warm-up
(50 iterations for ONNX Runtime, 2 s for trtexec), for at least 300 iterations, and at least
10 s when power is sampled. For ONNX Runtime on a GPU the time includes copying the input to
the GPU and the outputs back. Image decoding, resizing and box post-processing are not timed:
they are the same Python code everywhere and would hide the runtime differences.

**Latency** is reported as median (p50) and p95; FPS is 1000 / mean latency.

**Power** is sampled while the timed loop runs:
- `nvidia-smi` on laptops and desktops: GPU board power only, not the whole machine.
- `tegrastats` on Jetson: the module's total input power (`VDD_IN`).

Energy per frame (mJ) = mean power / FPS. Rows are only comparable when their power covers the
same thing; the table says which.

**Accuracy** comes from running the exported model on the full test split and scoring it with
pycocotools (`maxDets` 500, because aerial scenes are dense). The FP32 ONNX result has to match the
PyTorch mAP@50 (91.8%) within about half a point; if it does not, the export or the
pre-processing is wrong and no other row is trustworthy.

**Fairness rules.** Same ONNX file for every runtime on a device; same input resolution; GPU
clocks at their defaults on laptops, `nvpmodel -m 0` and `jetson_clocks` on Jetson (stated per
row); no other GPU load during a run. A runtime that silently falls back to CPU is treated as an
error, not a result.

## Repository layout

```
edgebench/
  export_onnx.py   checkpoint -> ONNX (+ FP16 copy), with checksum and graph summary
  latency.py       timing for ort-cpu, ort-cuda, ort-trt and trtexec, with optional power sampling
  power.py         nvidia-smi and tegrastats samplers
  evaluate.py      COCO mAP of an ONNX model with ONNX Runtime
  record.py        hand-entered results for devices the harness cannot drive (e.g. Hailo)
  report.py        results/*.json -> the table above
scripts/run_gpu.sh run every GPU configuration on one machine
docs/DEVICES.md    Jetson, Raspberry Pi 5 + Hailo-8 and CPU instructions
results/           one JSON per measurement, with the full environment it was taken in
```

## Not done yet

- INT8 calibration for TensorRT (needs a calibration cache built from training images).
- Running RF-DETR on Hailo-8: its transformer decoder may not compile with the Hailo Dataflow
  Compiler; see [docs/DEVICES.md](docs/DEVICES.md#raspberry-pi-5--hailo-8).
- End-to-end video FPS including decoding and post-processing.

## License

Code: [MIT](LICENSE). The detector checkpoint and the datasets it was trained on have their own
terms; see the [model card](https://huggingface.co/uwaisasghar/aerial-vehicle-detection-rfdetr).
