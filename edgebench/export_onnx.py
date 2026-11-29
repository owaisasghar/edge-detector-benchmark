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
    model.export(output_dir=str(tmp), opset_version=opset)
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
    # Converter bug: RF-DETR starts with Cast(input -> FLOAT). The converter drops that Cast as
    # redundant and wires the FP32 graph input straight into the now-FP16 Conv. Put a
    # Cast(-> FLOAT16) back between every FP32 graph input and its non-Cast consumers.
    fixed = 0
    for gin in model16.graph.input:
        if gin.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            continue
        consumers = [n for n in model16.graph.node if gin.name in n.input and n.op_type != "Cast"]
        if not consumers:
            continue
        cast_out = f"{gin.name}_as_fp16"
        cast = onnx.helper.make_node("Cast", [gin.name], [cast_out], name=f"{gin.name}_to_fp16",
                                     to=onnx.TensorProto.FLOAT16)
        for n in consumers:
            for i, name in enumerate(n.input):
                if name == gin.name:
                    n.input[i] = cast_out
        model16.graph.node.insert(0, cast)
        fixed += 1
    # Same bug inside the graph: the model's own Cast(-> FLOAT) nodes keep their FLOAT target while
    # the converter already declared their outputs FLOAT16. Retarget them; leave alone the casts the
    # converter inserted itself (graph outputs, blocked ops), which must stay FLOAT.
    inserted = ("graph_input_cast", "graph_output_cast", "_input_cast", "_output_cast", "_cast_to_")
    graph_outputs = {o.name for o in model16.graph.output}
    for node in model16.graph.node:
        if node.op_type != "Cast" or any(tag in node.name for tag in inserted):
            continue
        if any(o in graph_outputs for o in node.output):
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                attr.i = onnx.TensorProto.FLOAT16
                fixed += 1
    # Fail here, not at benchmark time, if any op still mixes FP32 and FP16.
    onnx.shape_inference.infer_shapes(model16, check_type=True, strict_mode=True)
    dst = src.with_name(src.stem + "_fp16.onnx")
    onnx.save(model16, str(dst))
    print(f"FP16 copy: inserted {fixed} input Cast node(s)")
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
