# Running on each device

Every device gets its own result files in `results/`, named `<device>_<backend>_<precision>.json`.
Copy them back to one machine and run `python -m edgebench.report --readme README.md`.

## Laptop or desktop with an NVIDIA GPU

- ONNX Runtime GPU needs CUDA and cuDNN libraries that match its build. If they came with PyTorch
  (pip wheels), the harness imports torch first so ONNX Runtime can find them.
- `ort-trt` also needs the TensorRT libraries, and the major version must match what ONNX Runtime
  was built against (TensorRT 10 for ONNX Runtime 1.2x/1.3x): `pip install "tensorrt-cu13<11"`
  (or the CUDA 12 build). TensorRT 11 fails with "libnvinfer.so.10: cannot open shared object
  file". Without the libraries the run stops with
  "TensorrtExecutionProvider was requested but the session runs on ...", which is intended.
- The first `ort-trt` run builds the engine (minutes); it is cached in `.trt_cache/`, and warm-up
  hides the build from the timings.
- Plug the laptop in and switch to the performance power profile for every run
  (`powerprofilesctl set performance`). On the "balanced" profile the same CPU run measured
  101 ms and 144 ms an hour apart. `nvidia-smi` power covers the GPU board only.
- After the laptop wakes from sleep the NVIDIA driver can fail with `CUDA failure 999` and an
  `Xid ... Node Reboot Required` line in `journalctl -k`. Only a reboot fixes it.

## NVIDIA Jetson (Orin Nano / Orin NX / AGX Orin)

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks         # max performance; record the mode in --device
python3 -m edgebench.latency --model models/rfdetr_small_aerial.onnx --backend trtexec \
    --precision fp16 --label "RF-DETR-S" --device "Jetson Orin Nano 8GB (MAXN)" \
    --save-engine models/rfdetr_fp16.engine --power tegrastats \
    --out results/orin-nano_trtexec_fp16.json
```

- `trtexec` lives in `/usr/src/tensorrt/bin/`; the harness finds it there.
- `tegrastats` may need `sudo` to report power rails.
- Power is read from `VDD_IN` (Orin) or `POM_5V_IN` with an `mW` unit (Xavier). Older Jetson Nano
  firmware prints `POM_5V_IN 4321/4300` without a unit; that format is not parsed yet.
- Accuracy on Jetson: `evaluate.py` with ONNX Runtime GPU for Jetson (from NVIDIA's Jetson Zoo), or
  run the engine through `trtexec --loadEngine` for speed and report the laptop's mAP for the same
  precision, stating that in the row.

## Raspberry Pi 5 + Hailo-8

The Hailo flow is different: the ONNX is compiled into a `.hef` with the Hailo Dataflow Compiler
on an x86 machine (it quantizes to INT8 using calibration images), then run on the Pi with HailoRT.

1. Check that the model compiles. RF-DETR's transformer decoder (deformable attention,
   `GridSample`) may not be supported by the compiler. Try parsing first:
   `hailo parser onnx models/rfdetr_small_aerial.onnx --hw-arch hailo8`.
2. If it does not parse, benchmark a detector the Hailo-8 supports (for example YOLOv8s from the
   Hailo Model Zoo, fine-tuned on the same data) and say so in the label. Do not present it as
   the RF-DETR model.
3. On the Pi: `hailortcli benchmark model.hef` (add `--measure-power` if your board supports it),
   then enter the numbers with:

```bash
python3 -m edgebench.record --label "YOLOv8s (Hailo)" --device "Raspberry Pi 5 + Hailo-8" \
    --backend hailort --precision int8 --fps <FPS> --power-w <W> \
    --power-scope "Hailo-8 chip" --source "hailortcli benchmark, HailoRT <version>" \
    --out results/pi5-hailo8_hailort_int8.json
```

## CPU only (any machine, including the Raspberry Pi 5 without Hailo)

```bash
python3 -m edgebench.latency --model models/rfdetr_small_aerial.onnx --backend ort-cpu \
    --label "RF-DETR-S" --device "Raspberry Pi 5 (CPU)" --iters 50 \
    --out results/pi5-cpu_ort-cpu_fp32.json
```
