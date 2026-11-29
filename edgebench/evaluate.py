"""Measure accuracy (COCO mAP) of an exported detector with ONNX Runtime.

Runs the ONNX model on every image of a COCO-format annotation file, decodes RF-DETR outputs
and scores them with pycocotools. Use it to check that each runtime/precision keeps the
accuracy of the PyTorch model, and write the numbers into a latency result file with --update.

  python -m edgebench.evaluate --model models/rfdetr_small_aerial.onnx \
      --images data/test/images --ann data/test/_annotations.coco.json \
      --backend ort-cuda --update results/laptop_ort-cuda_fp32.json

Use the same held-out test split as the model card (3,083 images) for numbers you publish.
Use --limit for a quick smoke test only.

RF-DETR ONNX contract assumed here (check it with `python -m edgebench.export_onnx` output):
  input  : 1 x 3 x R x R float32, RGB, resized without letterboxing, ImageNet mean/std
  outputs: boxes  1 x Q x 4  (cx, cy, w, h), normalised to 0..1
           logits 1 x Q x C  (sigmoid scores)
If the FP32 parity check fails, check this contract first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_bgr: np.ndarray, resolution: int) -> np.ndarray:
    import cv2

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (resolution, resolution), interpolation=cv2.INTER_LINEAR)
    x = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def split_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (boxes Qx4, logits QxC) for one image, whatever the output order."""
    boxes = logits = None
    for o in outputs:
        o = np.asarray(o)
        if o.ndim == 3 and o.shape[-1] == 4 and boxes is None:
            boxes = o[0]
        elif o.ndim == 3:
            logits = o[0]
    if boxes is None or logits is None:
        raise ValueError(f"unexpected output shapes: {[np.asarray(o).shape for o in outputs]}")
    return boxes.astype(np.float32), logits.astype(np.float32)


def decode(boxes_cxcywh: np.ndarray, logits: np.ndarray, width: int, height: int,
           single_class: bool, max_dets: int = 300, score_floor: float = 0.001):
    """Turn raw outputs into (xywh boxes in pixels, scores, class indices)."""
    probs = 1.0 / (1.0 + np.exp(-logits))  # Q x C
    if single_class:
        # One box per query, scored by its best class column.
        per_query = probs.max(axis=1)
        qidx = np.argsort(-per_query)[:max_dets]
        cls = np.zeros(len(qidx), dtype=np.int64)
        scores = per_query[qidx]
    else:
        # Top-k over (query, class) pairs, as in the RF-DETR / DETR post-processing.
        flat = probs.reshape(-1)
        top = np.argsort(-flat)[:max_dets]
        qidx, cls = np.divmod(top, probs.shape[1])
        scores = flat[top]
    keep = scores >= score_floor
    qidx, cls, scores = qidx[keep], cls[keep].astype(np.int64), scores[keep]
    b = boxes_cxcywh[qidx]
    cx, cy, w, h = b[:, 0] * width, b[:, 1] * height, b[:, 2] * width, b[:, 3] * height
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
    return xywh, scores, cls


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True, help="image directory")
    ap.add_argument("--ann", required=True, help="COCO annotation JSON for those images")
    ap.add_argument("--backend", default="ort-cuda", choices=("ort-cpu", "ort-cuda", "ort-trt"))
    ap.add_argument("--precision", default="fp32", choices=("fp32", "fp16"))
    ap.add_argument("--resolution", type=int, default=None, help="default: read from the ONNX input")
    ap.add_argument("--class-offset", type=int, default=0,
                    help="multi-class only: category_id = class index + offset")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N images (smoke test)")
    ap.add_argument("--update", default=None, help="latency result JSON to add the accuracy to")
    args = ap.parse_args(argv)

    import cv2
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from .latency import make_session

    gt = COCO(args.ann)
    cat_ids = sorted(gt.getCatIds())
    single_class = len(cat_ids) == 1
    img_ids = sorted(gt.getImgIds())[: args.limit] if args.limit else sorted(gt.getImgIds())

    sess = make_session(args.model, args.backend, args.precision)
    inp = sess.get_inputs()[0]
    resolution = args.resolution or (inp.shape[-1] if isinstance(inp.shape[-1], int) else None)
    if not resolution:
        raise SystemExit("the ONNX input has a dynamic size; pass --resolution")

    dets = []
    for img_id in img_ids:
        info = gt.loadImgs(img_id)[0]
        image = cv2.imread(str(Path(args.images) / info["file_name"]))
        if image is None:
            raise SystemExit(f"cannot read {info['file_name']}")
        h, w = image.shape[:2]
        boxes, logits = split_outputs(sess.run(None, {inp.name: preprocess(image, resolution)}))
        xywh, scores, classes = decode(boxes, logits, w, h, single_class)
        for box, score, c in zip(xywh, scores, classes):
            cat = cat_ids[0] if single_class else int(c) + args.class_offset
            dets.append({"image_id": img_id, "category_id": cat,
                         "bbox": [round(float(v), 2) for v in box], "score": round(float(score), 5)})

    if not dets:
        raise SystemExit("no detections at all: check the output contract in the module docstring")
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.params.imgIds = img_ids
    ev.params.maxDets = [1, 100, 500]  # dense aerial scenes: the model card reports mAR@500
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    accuracy = {
        "map50_95": round(float(ev.stats[0]) * 100, 2),
        "map50": round(float(ev.stats[1]) * 100, 2),
        "map75": round(float(ev.stats[2]) * 100, 2),
        "images": len(img_ids),
        "annotations": args.ann,
        "backend": args.backend,
        "precision": args.precision,
        "smoke_test_only": bool(args.limit),
    }
    print(json.dumps(accuracy, indent=2))
    if args.update:
        p = Path(args.update)
        result = json.loads(p.read_text(encoding="utf-8"))
        result["accuracy"] = accuracy
        p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return accuracy


if __name__ == "__main__":
    main()
