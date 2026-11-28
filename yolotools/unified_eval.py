"""One ground truth + one scorer + one operating point for BOTH detectors.

Every model is scored on the SAME YOLO label files, with the SAME metric code and the SAME thresholds (PROTOCOL).
Predictions are lists of dicts {'boxes': (N,4) xyxy in ORIGINAL pixels, 'scores': (N,)}; single class.
"""
import os
import numpy as np
import pandas as pd
from PIL import Image

from .boxes import iou_matrix, xywh_to_xyxy
from .yolo_dataset import read_yolo_label

IMG_EXT = (".png", ".jpg", ".jpeg")

PROTOCOL = dict(conf=0.001, nms_iou=0.6, max_det=100, pr_conf=0.25, pr_iou=0.5)

METRICS = ["test_map50", "test_map5095", "test_precision", "test_recall",
           "val_map50", "val_map5095", "ms_per_image"]


def list_images(root, split):
    return sorted(f for f in os.listdir(os.path.join(root, "images", split)) if f.lower().endswith(IMG_EXT))


def load_gt(root, split):
    """Ground truth from the YOLO label files, in ORIGINAL pixel coordinates (xyxy)."""
    out = []
    for f in list_images(root, split):
        with Image.open(os.path.join(root, "images", split, f)) as im:
            W, H = im.size
        _, xywh = read_yolo_label(os.path.join(root, "labels", split, os.path.splitext(f)[0] + ".txt"))
        out.append({"name": f, "W": W, "H": H,
                    "boxes": xywh_to_xyxy(xywh).reshape(-1, 4) * np.array([W, H, W, H], float)})
    return out


def precision_recall(preds, gts, conf=PROTOCOL["pr_conf"], iou_thr=PROTOCOL["pr_iou"]):
    """Precision / recall at ONE fixed confidence (COCO-style greedy matching, highest score first)."""
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        scores = np.asarray(p["scores"], float).reshape(-1)
        boxes = np.asarray(p["boxes"], float).reshape(-1, 4)
        keep = scores >= conf
        boxes, scores = boxes[keep], scores[keep]
        boxes = boxes[np.argsort(-scores, kind="stable")]
        gb = np.asarray(g["boxes"], float).reshape(-1, 4)
        used = np.zeros(len(gb), bool)
        ious = iou_matrix(boxes, gb)
        for k in range(len(boxes)):
            free = np.where(~used)[0]
            if len(free):
                j = free[np.argmax(ious[k, free])]
                if ious[k, j] >= iou_thr:
                    used[j] = True
                    tp += 1
                    continue
            fp += 1
        fn += int((~used).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def map_scores(preds, gts):
    """(mAP@0.5, mAP@0.5:0.95) with torchmetrics (COCO-style, 101-point) - the same code for every model."""
    import torch
    from torchmetrics.detection import MeanAveragePrecision
    metric = MeanAveragePrecision(box_format="xyxy", max_detection_thresholds=[1, 10, 100])
    P, G = [], []
    for p, g in zip(preds, gts):
        sc = np.asarray(p["scores"], np.float32).reshape(-1)
        P.append({"boxes": torch.as_tensor(np.asarray(p["boxes"], np.float32).reshape(-1, 4)),
                  "scores": torch.as_tensor(sc),
                  "labels": torch.zeros(len(sc), dtype=torch.long)})
        gb = np.asarray(g["boxes"], np.float32).reshape(-1, 4)
        G.append({"boxes": torch.as_tensor(gb), "labels": torch.zeros(len(gb), dtype=torch.long)})
    metric.update(P, G)
    r = metric.compute()
    return max(float(r["map_50"]), 0.0), max(float(r["map"]), 0.0)


def predict_ultra(weights, root, split, imgsz, device=0, conf=PROTOCOL["conf"],
                  nms_iou=PROTOCOL["nms_iou"], max_det=PROTOCOL["max_det"]):
    """Run an Ultralytics checkpoint image by image. Returns (preds, median inference ms per image)."""
    from ultralytics import YOLO
    model = YOLO(weights)
    preds, ms = [], []
    for f in list_images(root, split):
        r = model.predict(os.path.join(root, "images", split, f), imgsz=imgsz, conf=conf, iou=nms_iou,
                          max_det=max_det, device=device, verbose=False)[0]
        preds.append({"boxes": r.boxes.xyxy.cpu().numpy(), "scores": r.boxes.conf.cpu().numpy()})
        ms.append(float(r.speed["inference"]))
    return preds, float(np.median(ms[3:] if len(ms) > 6 else ms))


def summarise(df, metrics=METRICS):
    """mean +- std over seeds, one row per (model, variant)."""
    rows = []
    for (m, v), d in df.groupby(["model", "variant"], sort=False):
        row = {"model": m, "variant": v, "runs": len(d)}
        for c in metrics:
            if c in d:
                row[c] = f"{d[c].mean():.3f} +- {d[c].std():.3f}" if len(d) > 1 else f"{d[c].mean():.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def compare(df, metric, a, b):
    """One sentence: is b better than a? a, b = (model, variant). Verdict = do the per-seed ranges overlap?"""
    x = df[(df.model == a[0]) & (df.variant == a[1])][metric].to_numpy(float)
    y = df[(df.model == b[0]) & (df.variant == b[1])][metric].to_numpy(float)
    if len(x) == 0 or len(y) == 0:
        return f"{metric}: missing runs for {a} or {b}"
    diff = y.mean() - x.mean()
    if len(x) < 2 or len(y) < 2:
        verdict = "only one seed - cannot judge noise"
    elif y.min() > x.max() or x.min() > y.max():
        verdict = "clear: per-seed ranges do not overlap"
    else:
        verdict = "unclear: per-seed ranges overlap"
    return (f"{metric}: {a[0]}/{a[1]} {x.mean():.3f} -> {b[0]}/{b[1]} {y.mean():.3f} "
            f"(difference {diff:+.3f}; {verdict}; n={len(x)} vs {len(y)})")
