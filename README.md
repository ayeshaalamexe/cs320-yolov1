# cs320-yolov1
CS-320 ANN and deep learning: YOLOv1 — reproduce, extend, ablate (pedestrian detection: original YOLO vs modern YOLO).

## Team and Contribution Log
- **Ayesha** — Paper lead: study and reproduce the original YOLOv1 baseline; ablation: baseline vs modern YOLO
- **Hassaan Adil**: Data Lead: dataset loading, annotation conversion, dataset splits, quality checks, statistics, and evaluation-data preparation; also VOC 2007 / NMS / mAP and augmentation ablation
- **Sara** — Experiments lead: result tables and plots, inference demo, report; ablation: confidence thresholds and input sizes

## Hassaan's components
| Component | Where |
|---|---|
| Penn-Fudan → YOLO dataset, split manifest, quality checks, stats | `notebooks/Hassaan_Adil_Data_Lead.ipynb`, `yolotools/penn_fudan.py`, `yolotools/quality.py`, `PennFudanYOLO/` |
| VOC 2007 loader (+ YOLOv1 7×7×25 target encoder, augmentation) | `yolotools/voc2007.py`, `yolotools/augment.py` |
| NMS + YOLOv1 output decoding | `yolotools/nms.py` |
| mAP@0.5 (VOC07 11-pt / all-point), P/R at threshold | `yolotools/metrics.py`, `yolotools/evaluate.py` |
| Hassaan data lead notebook for Sara to continue | `notebooks/data_lead__code_file.ipynb` (original attached notebook, preserved exactly) |
| Consolidated Penn-Fudan / VOC / NMS / mAP / ablation workflow | `notebooks/Hassaan_Adil_Data_Lead.ipynb` |
| Augmentation ablation (Ultralytics, 3 seeds) | `notebooks/data_lead__code_file.ipynb`, `notebooks/Hassaan_Adil_Data_Lead.ipynb`, `yolotools/ablation.py`, `results/` |
| Write-up | `docs/Hassaan_Data_Lead_Report.md` |
| Unified comparison: YOLOv1 vs YOLO11n × augmentation (same GT, scorer, thresholds, 3 seeds) | yolotools/unified_eval.py, yolotools/unified_models.py, results/unified/, docs/UNIFIED_PROTOCOL.md |

## Unified results (Penn-Fudan test, 26 images, 3 seeds, 448 px)
| Model | Augmentation | mAP@0.5 | mAP@0.5:0.95 | Recall@0.25 |
|---|---|---|---|---|
| YOLOv1 (ResNet-34) | none | 0.277 | 0.061 | 0.283 |
| YOLOv1 (ResNet-34) | on | 0.266 | 0.076 | 0.215 |
| YOLO11n | none | 0.922 | 0.660 | 0.863 |
| YOLO11n | on | 0.968 | 0.764 | 0.913 |

Both models use the same ground truth, scorer and thresholds. Details: `results/unified/unified_report.md`, `docs/UNIFIED_PROTOCOL.md`.

## Repository layout

- `Paper lead/` - Ayesha's paper lead notebook and outputs; retained as supplied.
- `notebooks/data_lead__code_file.ipynb` - Hassaan's original data lead notebook and Sara's handover point; its notebook cells, outputs, and metadata are preserved.
- `notebooks/Hassaan_Adil_Data_Lead.ipynb` - consolidated supporting workflow for Penn-Fudan, VOC, NMS/mAP, and augmentation.
- `YOLOv1_PennFudan_CS320.ipynb` - original team notebook.
- `yolotools/` - reusable dataset, augmentation, NMS, metrics, evaluation, and ablation code.
- `scripts/` - Penn-Fudan preparation CLI and notebook builder.
- `PennFudanYOLO/` - prepared YOLO images and labels, split manifest, metadata, quality reports, and dataset figures.
- `results/` - augmentation results and unified comparison outputs. Unified outputs have one canonical location: `results/unified/`.
- `docs/` - data lead report, unified evaluation protocol, and Git handover notes.
- `tests/` - automated checks for core data and evaluation utilities.

## Quick start

Install dependencies, then recreate the local dataset (downloads the public Penn-Fudan archive if needed):

```bash
python -m pip install -r requirements.txt
python scripts/prepare_penn_fudan.py --out PennFudanYOLO --manifest PennFudanYOLO/split_manifest.csv
```

`PennFudanYOLO/` already contains the prepared images and labels in this repository. If you need to regenerate them, the script downloads the public Penn-Fudan archive and refreshes the dataset outputs. `PennFudanYOLO/data.yaml` has a Colab path; update its `path:` to the dataset's absolute location for local Ultralytics training. Open `notebooks/data_lead__code_file.ipynb` in Colab for Hassaan's data lead work; Sara should continue her experiments in a new section of this notebook. The consolidated supporting workflow is `notebooks/Hassaan_Adil_Data_Lead.ipynb`.

Run the project checks with `python -m pytest tests` (or `python -m pytest tests -q`).

## Using the tools in your own notebook
```python
from yolotools.voc2007 import VOC2007Detection, download_voc2007
from yolotools.evaluate import evaluate_yolov1
devkit = download_voc2007('/content/data')
train = VOC2007Detection(devkit, 'trainval', 448, augment=True)      # (image 3x448x448, target 7x7x25)
test  = VOC2007Detection(devkit, 'test', 448)                        # augment=False for evaluation
res, preds, gts = evaluate_yolov1(model, test, B=2, C=20, device='cuda', score_thr=0.01, nms_iou=0.5)
```
Dataset notes: `PennFudanYOLO/README_dataset.md`. Do **not** tune hyper-parameters on the test split. Sara's confidence-threshold and input-size experiments, inference demo, final report, and presentation remain her handover items. The project guide requires at least five one-factor-at-a-time experiments from a fixed baseline in the final ablation table; Sara should make sure the combined team results meet that count. This repository records Hassaan's data lead work and the existing Ayesha paper lead work.

