"""Export the aerial RF-DETR checkpoint to ONNX (and optionally an FP16 copy).

  python -m edgebench.export_onnx --out models/
      downloads checkpoint_best_total.pth from uwaisasghar/aerial-vehicle-detection-rfdetr
      and writes models/rfdetr_small_aerial.onnx

  python -m edgebench.export_onnx --weights path/to/checkpoint.pth --out models/ --fp16-copy

Requires: pip install "rfdetr>=1.9,<2" huggingface_hub onnx onnxsim (onnxconverter-common for --fp16-copy)

After exporting, run the FP32 parity check in the README before benchmarking anything else:
the FP32 ONNX must reproduce the PyTorch mAP@50 (91.8%) within about half a point.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HF_REPO = "uwaisasghar/aerial-vehicle-detection-rfdetr"
HF_FILE = "checkpoint_best_total.pth"
# SHA-256 published on the model card.
HF_SHA256 = "b7d80101d36bce349a09e3ee2965bc99195eafcb73054dd552e4b486d909202e"


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_weights(weights: str | None) -> Path:
    if weights:
        return Path(weights)
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(HF_REPO, HF_FILE))
    digest = sha256(path)
    if digest != HF_SHA256:
        raise SystemExit(f"checksum mismatch for {path}: {digest}")
    return path


def export_rfdetr(weights: Path, out_dir: Path, resolution: int | None, opset: int) -> Path:
    try:
        from rfdetr import RFDETRSmall
    except ImportError as e:  # pragma: no cover
        raise SystemExit('rfdetr is not installed: pip install "rfdetr>=1.9,<2"') from e

    kwargs = {"pretrain_weights": str(weights)}
    if resolution:
        kwargs["resolution"] = resolution
    model = RFDETRSmall(**kwargs)
    tmp = out_dir / "_rfdetr_export"
    tmp.mkdir(parents=True, exist_ok=True)
    # rfdetr writes inference_model.onnx into output_dir.
    model.export(output_dir=str(tmp), opset_version=opset, simplify=True)
    produced = sorted(tmp.glob("*.onnx"))
    if not produced:
        raise SystemExit(f"rfdetr export produced no .onnx file in {tmp}")
    target = out_dir / "rfdetr_small_aerial.onnx"
    shutil.move(str(produced[0]), target)
    shutil.rmtree(tmp, ignore_errors=True)
    return target


def fp16_copy(src: Path) -> Path:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(src))
    # keep_io_types: inputs/outputs stay FP32 so the same pre/post-processing works.
    model16 = float16.convert_float_to_float16(model, keep_io_types=True)
    dst = src.with_name(src.stem + "_fp16.onnx")
    onnx.save(model16, str(dst))
    return dst


def describe(path: Path) -> None:
    import onnx

    m = onnx.load(str(path))
    onnx.checker.check_model(m)

    def shape(v):
        return [d.dim_value or d.dim_param or "?" for d in v.type.tensor_type.shape.dim]

    print(f"{path}  ({path.stat().st_size / 1e6:.1f} MB, opset {m.opset_import[0].version})")
    for v in m.graph.input:
        print(f"  input  {v.name}: {shape(v)}")
    for v in m.graph.output:
        print(f"  output {v.name}: {shape(v)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help="local checkpoint (default: download from Hugging Face)")
    ap.add_argument("--out", default="models", help="output directory")
    ap.add_argument("--resolution", type=int, default=None, help="override input resolution")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--fp16-copy", action="store_true", help="also write an FP16 ONNX for ort-cuda")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_rfdetr(get_weights(args.weights), out_dir, args.resolution, args.opset)
    describe(onnx_path)
    if args.fp16_copy:
        describe(fp16_copy(onnx_path))


if __name__ == "__main__":
    main()
