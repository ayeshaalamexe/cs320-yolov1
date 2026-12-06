# cs320-yolov1
CS-320 ANN and deep learning: YOLOv1 — reproduce, extend, ablate (pedestrian detection: original YOLO vs modern YOLO).

## Team and Contribution Log
- **Ayesha** — Paper lead: study and reproduce the original YOLOv1 baseline; ablation: baseline vs modern YOLO
- **Hassaan Adil**: Data Lead: dataset loading, annotation conversion, dataset splits, quality checks, statistics, and evaluation-data preparation; also VOC 2007 / NMS / mAP and augmentation ablation
- **Sara Ilyas** — Experiments lead: result tables and plots, interactive inference demo, report; ablation: confidence thresholds and input image sizes (YOLOv1 vs YOLO11n), plus a low-resolution robustness test

## Hassaan's components
| Component | Where |
|---|---|
| Penn-Fudan → YOLO dataset, split manifest, quality checks, stats | `notebooks/Hassaan_Adil_Data_Lead.ipynb`, `yolotools/penn_fudan.py`, `yolotools/quality.py`, `PennFudanYOLO/` |
| VOC 2007 loader (+ YOLOv1 7×7×25 target encoder, augmentation) | `yolotools/voc2007.py`, `yolotools/augment.py` |
| NMS + YOLOv1 output decoding | `yolotools/nms.py` |
| mAP@0.5 (VOC07 11-pt / all-point), P/R at threshold | `yolotools/metrics.py`, `yolotools/evaluate.py` |
| Notebook for VOC / NMS / mAP | `notebooks/Hassaan_Adil_Data_Lead.ipynb` |
| Augmentation ablation (Ultralytics, 3 seeds) | `notebooks/Hassaan_Adil_Data_Lead.ipynb`, `yolotools/ablation.py`, `results/` |
| Write-up | `docs/Hassaan_Data_Lead_Report.md` |
## Sara's components
| Component | Where |
|---|---|
| Experiments notebook (setup, training of both models, ablations, plots, demo) | `Sara_Experiments_Lead.ipynb` |
| Ablation 1: confidence threshold (precision / recall / F1, both models, val) | `results/ablation_confidence_val.csv`, `results/figures/conf_sweep_prf.png`, `results/figures/conf_pr_tradeoff.png` |
| Ablation 2a: network input size (YOLO11n, 320 to 640 px, val) | `results/ablation_imgsz_yolo11n_val.csv`, `results/ablation_imgsz_x_conf_yolo11n_val.csv`, `results/figures/imgsz_map_and_speed.png`, `results/figures/f1_heatmap_size_conf.png` |
| Ablation 2b: low-resolution robustness (both models, val) | `results/ablation_low_resolution_val.csv`, `results/figures/low_resolution_robustness.png` |
| Accuracy vs speed trade-off | `results/figures/accuracy_vs_speed.png` |
| Final test results (settings chosen on val, test scored once) | `results/final_test_results.csv` |
| Result tables and summary | `results/sara_results.md`, `results/sara_base_runs.csv` |
| Detection examples | `results/figures/demo_test_detections.png`, `results/figures/demo_conf_effect.png` |
| Interactive demo (Gradio web page) | last cell of `Sara_Experiments_Lead.ipynb` |

**Protocol.** Both models use the team's unified protocol (`docs/UNIFIED_PROTOCOL.md`, `yolotools/unified_eval.py`, `yolotools/unified_models.py`): YOLOv1 (ResNet-34) and YOLO11n, default augmentation, seed 0. Confidence threshold and input size were chosen on the **val** split; the **test** split was scored once.

**Notes and limitations.**
- YOLOv1 only accepts 448 px input (its head flattens a 7x7x1024 map into a fully-connected layer), so its "size" study is a low-resolution test: the image is downscaled to a smaller size and upscaled back to 448. The same test is applied to YOLO11n for a fair comparison; YOLO11n additionally gets a native input-size sweep.
- YOLO11n was trained at 448 px and evaluated at other sizes without retraining.
- Small data: 25 val and 26 test images, one seed, so small differences are not evidence.
- Full tables and numbers: `results/sara_results.md`.

**Interactive demo.** Run all cells of `Sara_Experiments_Lead.ipynb` up to the demo cell on a Colab GPU; it prints a temporary public Gradio link. Tabs: live demo (upload an image, choose model, confidence, input size, low-resolution test), test-set browser (ground truth vs predictions), ablation tables and plots, team results, and a Q&A summary.

## Quick start (Colab)
1. Open a notebook from `notebooks/` in Colab and run all cells (they write the `yolotools` package themselves).
2. Dataset for training: `PennFudanYOLO/data.yaml` (`path:` is rewritten by the notebooks).
3. Tests (local or Colab): `pip install pytest pillow numpy pandas matplotlib && python -m pytest tests`
4. Sara's experiments and demo: open `Sara_Experiments_Lead.ipynb` in Colab (GPU runtime). Her cells follow Ayesha's and Hassaan's unchanged notebook cells; its setup cell downloads Penn-Fudan, trains both models and runs the ablations. 

## Using the tools in your own notebook
```python
from yolotools.voc2007 import VOC2007Detection, download_voc2007
from yolotools.evaluate import evaluate_yolov1
devkit = download_voc2007('/content/data')
train = VOC2007Detection(devkit, 'trainval', 448, augment=True)      # (image 3x448x448, target 7x7x25)
test  = VOC2007Detection(devkit, 'test', 448)                        # augment=False for evaluation
res, preds, gts = evaluate_yolov1(model, test, B=2, C=20, device='cuda', score_thr=0.01, nms_iou=0.5)
```
Dataset notes: `PennFudanYOLO/README_dataset.md`. Do **not** tune hyper-parameters on the test split.

