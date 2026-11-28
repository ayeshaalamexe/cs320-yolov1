"""Both detectors on the same data and the same scorer.

* YOLOv1  : Ayesha's model (ResNet-34 backbone + YOLOv1 head) and loss, unchanged, and her training recipe
            (Adam 3e-5, 3 frozen epochs, warm-up, AMP, grad-clip 10, batch 8).
            Changes (on purpose): data from the YOLO label files; paper-style box-aware augmentation for the
            aug switch; best epoch chosen by val fitness (0.1*mAP50 + 0.9*mAP50-95) instead of val loss.
* YOLO11n : Ultralytics, same augmentation settings as the earlier ablation.
* run_matrix : model x augmentation x seed, results appended to a CSV after every run.
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader, Dataset

from . import unified_eval as ev
from .nms import postprocess_yolov1
from .voc2007 import encode_yolov1_target
from .yolo_dataset import YoloFolderDataset

S, B, C = 7, 2, 1
IMG = 448


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


class V1Data(Dataset):
    """(image 3x448x448 in 0-1, target 7x7x6) from the YOLO label files. augment=True -> yolotools.augment."""

    def __init__(self, root, split, augment=False, seed=0, aug_kwargs=None):
        self.base = YoloFolderDataset(root, split, IMG, augment, aug_kwargs)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        arr, xywh, labels = self.base.sample(i, self.rng)
        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        t = torch.from_numpy(encode_yolov1_target(xywh, labels, S, C))
        return x, t


class YOLOv1(nn.Module):
    def __init__(self, S=7, B=2, C=1, pretrained=True):
        super().__init__()
        self.S, self.B, self.C = S, B, C
        weights = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
        resnet = torchvision.models.resnet34(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.head = nn.Sequential(
            nn.Conv2d(512, 1024, 3, stride=2, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
            nn.Conv2d(1024, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
            nn.Flatten(),
            nn.Linear(7 * 7 * 1024, 4096),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(4096, S * S * (B * 5 + C)),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.backbone(x)
        x = self.head(x)
        return x.view(-1, self.S, self.S, self.B * 5 + self.C)


def cell_iou(p, t, S=7):
    pw, ph = p[..., 2].abs() * S, p[..., 3].abs() * S
    tw, th = t[..., 2] * S, t[..., 3] * S
    p1x, p2x = p[..., 0] - pw / 2, p[..., 0] + pw / 2
    p1y, p2y = p[..., 1] - ph / 2, p[..., 1] + ph / 2
    t1x, t2x = t[..., 0] - tw / 2, t[..., 0] + tw / 2
    t1y, t2y = t[..., 1] - th / 2, t[..., 1] + th / 2
    iw = (torch.min(p2x, t2x) - torch.max(p1x, t1x)).clamp(min=0)
    ih = (torch.min(p2y, t2y) - torch.max(p1y, t1y)).clamp(min=0)
    inter = iw * ih
    union = pw * ph + tw * th - inter + 1e-6
    return inter / union


class YOLOLoss(nn.Module):
    def __init__(self, S=7, B=2, C=1, l_coord=5.0, l_noobj=0.5):
        super().__init__()
        self.S, self.B, self.C = S, B, C
        self.l_coord, self.l_noobj = l_coord, l_noobj

    def forward(self, pred, target):
        N = pred.shape[0]
        obj = target[..., 4]
        noobj = 1 - obj
        b1, b2 = pred[..., 0:5], pred[..., 5:10]
        iou1 = cell_iou(b1[..., :4], target[..., :4], self.S)
        iou2 = cell_iou(b2[..., :4], target[..., :4], self.S)
        r2 = (iou2 > iou1).float().unsqueeze(-1)
        resp = r2 * b2 + (1 - r2) * b1
        best_iou = torch.max(iou1, iou2).detach()
        l_xy = (obj.unsqueeze(-1) * (resp[..., 0:2] - target[..., 0:2]) ** 2).sum()
        pwh = torch.sign(resp[..., 2:4]) * torch.sqrt(resp[..., 2:4].abs() + 1e-6)
        twh = torch.sqrt(target[..., 2:4])
        l_wh = (obj.unsqueeze(-1) * (pwh - twh) ** 2).sum()
        l_obj = (obj * (resp[..., 4] - best_iou) ** 2).sum()
        l_noobj = (noobj * (b1[..., 4] ** 2 + b2[..., 4] ** 2)).sum()
        l_cls = (obj.unsqueeze(-1) * (pred[..., 10:] - target[..., 5:]) ** 2).sum()
        total = (self.l_coord * (l_xy + l_wh) + l_obj + self.l_noobj * l_noobj + l_cls) / N
        parts = dict(xy=l_xy.item() / N, wh=l_wh.item() / N, obj=l_obj.item() / N,
                     noobj=l_noobj.item() / N, cls=l_cls.item() / N)
        return total, parts


@torch.no_grad()
def predict_v1(model, root, split, gts, device="cuda", conf=ev.PROTOCOL["conf"],
               nms_iou=ev.PROTOCOL["nms_iou"], max_det=ev.PROTOCOL["max_det"], batch_size=16):
    """Boxes in ORIGINAL pixels, same thresholds as every other model (ev.PROTOCOL)."""
    model.eval()
    ds = YoloFolderDataset(root, split, IMG, augment=False)
    assert [f for f in ds.files] == [g["name"] for g in gts], "image order differs from the ground truth"
    preds = []
    for s in range(0, len(ds), batch_size):
        idx = list(range(s, min(len(ds), s + batch_size)))
        x = torch.stack([ds.image_tensor(i) for i in idx]).to(device)
        out = model(x).float().cpu().numpy()
        for k, i in enumerate(idx):
            d = postprocess_yolov1(out[k], B, C, conf, nms_iou, max_det)
            sc = np.array([gts[i]["W"], gts[i]["H"], gts[i]["W"], gts[i]["H"]], float)
            preds.append({"boxes": d["boxes"] * sc, "scores": d["scores"]})
    return preds


@torch.no_grad()
def speed_v1(model, device="cuda", n=100, warmup=10):
    """Forward-pass time for ONE 448x448 image (ms), after warm-up."""
    model.eval()
    x = torch.rand(1, 3, IMG, IMG, device=device)
    for _ in range(warmup):
        model(x)
    _sync(device)
    t0 = time.time()
    for _ in range(n):
        model(x)
    _sync(device)
    return 1000 * (time.time() - t0) / n


def train_v1(tag, root, augment, seed, ckpt_dir, epochs=30, lr=3e-5, freeze_epochs=3, warmup_steps=100,
             batch_size=8, device="cuda", pretrained=True, log=print):
    """Ayesha's recipe; best epoch chosen by validation fitness. Returns the per-epoch history."""
    seed_everything(seed)
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    gen = torch.Generator()
    gen.manual_seed(seed)
    tr_loader = DataLoader(V1Data(root, "train", augment=augment, seed=seed), batch_size=batch_size,
                           shuffle=True, generator=gen)
    va_loader = DataLoader(V1Data(root, "val"), batch_size=batch_size, shuffle=False)
    val_gts = ev.load_gt(root, "val")

    model = YOLOv1(S, B, C, pretrained).to(device)
    criterion = YOLOLoss(S, B, C)
    opt = optim.Adam(model.parameters(), lr=lr)
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    hist, best, step = [], -1.0, 0
    for ep in range(epochs):
        t0 = time.time()
        freeze = ep < freeze_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not freeze
        model.train()
        if freeze:
            model.backbone.eval()
        tot, n = 0.0, 0
        for xb, tb in tr_loader:
            xb, tb = xb.to(device), tb.to(device)
            if step < warmup_steps:
                for g in opt.param_groups:
                    g["lr"] = lr * (step + 1) / warmup_steps
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                pred = model(xb)
            loss, _ = criterion(pred.float(), tb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            tot += loss.item() * xb.size(0)
            n += xb.size(0)

        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for xb, tb in va_loader:
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    pred = model(xb.to(device))
                loss, _ = criterion(pred.float(), tb.to(device))
                vt += loss.item() * xb.size(0)
                vn += xb.size(0)
        m50, m5095 = ev.map_scores(predict_v1(model, root, "val", val_gts, device), val_gts)
        fit = 0.1 * m50 + 0.9 * m5095
        if fit > best:
            best = fit
            torch.save({"model": model.state_dict(), "epoch": ep}, best_path)
        hist.append(dict(epoch=ep + 1, train_loss=tot / n, val_loss=vt / vn, val_map50=m50,
                         val_map5095=m5095, fitness=fit))
        log(f"[{tag}] epoch {ep + 1:2d}/{epochs} | train {tot / n:.3f} | val loss {vt / vn:.3f} | "
            f"val mAP50 {m50:.3f} | fitness {fit:.3f} | {time.time() - t0:.0f}s")
    return hist


def run_v1(variant, seed, root, ckpt_dir, epochs=30, device="cuda", pretrained=True, **kw):
    tag = f"yolov1_{variant}_seed{seed}"
    hist = train_v1(tag, root, variant == "default_aug", seed, ckpt_dir, epochs=epochs, device=device,
                    pretrained=pretrained, **kw)
    model = YOLOv1(S, B, C, pretrained=False).to(device)
    ck = torch.load(os.path.join(ckpt_dir, f"{tag}_best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    row = {"model": "yolov1", "variant": variant, "seed": seed, "imgsz": IMG, "epochs": epochs,
           "best_epoch": ck["epoch"] + 1}
    for split in ("val", "test"):
        gts = ev.load_gt(root, split)
        preds = predict_v1(model, root, split, gts, device)
        m50, m5095 = ev.map_scores(preds, gts)
        prec, rec = ev.precision_recall(preds, gts)
        row.update({f"{split}_map50": m50, f"{split}_map5095": m5095,
                    f"{split}_precision": prec, f"{split}_recall": rec})
    row["ms_per_image"] = speed_v1(model, device)
    row["params_M"] = sum(q.numel() for q in model.parameters()) / 1e6
    with open(os.path.join(ckpt_dir, f"{tag}_history.json"), "w") as f:
        json.dump(hist, f)
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return row


YOLO_AUG = {
    "no_aug": dict(hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0, scale=0, shear=0, perspective=0,
                   flipud=0, fliplr=0, mosaic=0, mixup=0, close_mosaic=0, augmentations=[]),
    "default_aug": dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0, translate=0.1, scale=0.5, shear=0,
                        perspective=0, flipud=0, fliplr=0.5, mosaic=1.0, mixup=0, close_mosaic=10),
}


def run_yolo(variant, seed, root, runs_dir, imgsz=448, epochs=50, batch=16, model_name="yolo11n.pt",
             device=0, workers=2):
    from ultralytics import YOLO
    data = os.path.join(root, "data.yaml")
    name = f"yolo11n_{variant}_seed{seed}_{imgsz}"
    model = YOLO(model_name)
    model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, seed=seed, project=runs_dir, name=name,
                exist_ok=True, plots=False, verbose=False, device=device, workers=workers, **YOLO_AUG[variant])
    best_path = str(model.trainer.best)
    best = YOLO(best_path)
    row = {"model": "yolo11n", "variant": variant, "seed": seed, "imgsz": imgsz, "epochs": epochs,
           "best_path": best_path}
    for split in ("val", "test"):
        gts = ev.load_gt(root, split)
        preds, ms = ev.predict_ultra(best_path, root, split, imgsz, device=device)
        m50, m5095 = ev.map_scores(preds, gts)
        prec, rec = ev.precision_recall(preds, gts)
        native = best.val(data=data, split=split, imgsz=imgsz, conf=ev.PROTOCOL["conf"],
                          iou=ev.PROTOCOL["nms_iou"], plots=False, verbose=False, device=device)
        row.update({f"{split}_map50": m50, f"{split}_map5095": m5095,
                    f"{split}_precision": prec, f"{split}_recall": rec,
                    f"{split}_native_map50": float(native.box.map50)})
        if split == "test":
            row["ms_per_image"] = ms
    row["params_M"] = sum(q.numel() for q in best.model.parameters()) / 1e6
    return row


def run_matrix(root, out_csv, seeds=(0, 1, 2), models=("yolov1", "yolo11n"), variants=("no_aug", "default_aug"),
               v1_epochs=30, yolo_epochs=50, yolo_imgsz=448, ckpt_dir="/content/ckpt", runs_dir="/content/runs",
               v1_device="cuda", yolo_device=0, v1_pretrained=True):
    """model x variant x seed. Appends to out_csv after every run; finished runs are skipped on re-run."""
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {(r["model"], r["variant"], int(r["seed"])) for r in rows}
    for model in models:
        for variant in variants:
            for seed in seeds:
                if (model, variant, seed) in done:
                    print(f"skip (already done): {model} / {variant} / seed {seed}")
                    continue
                print("=" * 70, f"\n{model} | {variant} | seed {seed}", sep="")
                if model == "yolov1":
                    row = run_v1(variant, seed, root, ckpt_dir, epochs=v1_epochs, device=v1_device,
                                 pretrained=v1_pretrained)
                else:
                    row = run_yolo(variant, seed, root, runs_dir, imgsz=yolo_imgsz, epochs=yolo_epochs,
                                   device=yolo_device)
                rows.append(row)
                os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
                pd.DataFrame(rows).to_csv(out_csv, index=False)
    return pd.DataFrame(rows)
