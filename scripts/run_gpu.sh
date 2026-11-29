#!/usr/bin/env bash
# Run every ONNX Runtime configuration on this machine's NVIDIA GPU (plus CPU for reference).
# Usage: scripts/run_gpu.sh models/rfdetr_small_aerial.onnx "RTX 4060 Laptop"
set -euo pipefail
model="${1:?usage: run_gpu.sh <model.onnx> <device name>}"
device="${2:?usage: run_gpu.sh <model.onnx> <device name>}"
slug=$(echo "$device" | tr '[:upper:] ' '[:lower:]-' | tr -cd 'a-z0-9-')
fp16="${model%.onnx}_fp16.onnx"

run() {  # backend precision model
  python -m edgebench.latency --model "$3" --backend "$1" --precision "$2" \
    --label "RF-DETR-S" --device "$device" --power nvidia-smi \
    --out "results/${slug}_$1_$2.json" || echo "!! $1 $2 failed (see message above)"
}

# CPU reference run: the device name comes from /proc/cpuinfo (e.g. "AMD Ryzen 7 8845HS ...").
python -m edgebench.latency --model "$model" --backend ort-cpu --label "RF-DETR-S" \
  --iters 50 --out "results/${slug}-cpu_ort-cpu_fp32.json" || true
run ort-cuda fp32 "$model"
[ -f "$fp16" ] && run ort-cuda fp16 "$fp16"
run ort-trt fp32 "$model"
run ort-trt fp16 "$model"
python -m edgebench.report
