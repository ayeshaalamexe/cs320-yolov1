# Unified comparison - YOLOv1 (ResNet-34) vs YOLO11n, with and without augmentation

Penn-Fudan, split 119 / 25 / 26 (team manifest), seeds [0, 1, 2], 448 px.

## Protocol (identical for both models)
* Ground truth: the YOLO label files in `PennFudanYOLO/labels` (official annotation boxes).
* Scorer: torchmetrics MeanAveragePrecision (COCO-style 101-point) on original-pixel boxes. For YOLO11n the Ultralytics `val()` mAP@0.5 is stored as `*_native_map50` (cross-check).
* Detections: conf >= 0.001, NMS IoU 0.6, at most 100 per image.
* Precision/recall: at conf >= 0.25, IoU 0.5, greedy matching.
* Best epoch: highest validation fitness (0.1 mAP50 + 0.9 mAP50-95). Test split evaluated once, after training.
* Speed: model forward for one image, batch 1, fp32, same GPU.

## Known differences that remain
* "Original YOLO" here is Ayesha's YOLOv1: ResNet-34 (ImageNet-pretrained) backbone + YOLOv1 head, not the 24-layer Darknet of the paper.
* YOLO11n is COCO-pretrained (it already knows `person`); YOLOv1's head is trained from scratch.
* Augmentation differs in kind: YOLOv1 = HSV + flip + scale/translate (paper style, no mosaic); YOLO11n = Ultralytics default (adds mosaic).
* Epochs / optimiser follow each model's own recipe (YOLOv1: 30 epochs Adam 3e-5; YOLO11n: 50 epochs Ultralytics auto optimiser).
* YOLOv1 predicts one object per 7x7 cell, which caps its recall.
* 26 test images / 73 pedestrians: differences smaller than the seed-to-seed spread are not evidence.

## Results (mean +- std over seeds)
| model | variant | runs | test_map50 | test_map5095 | test_precision | test_recall | val_map50 | val_map5095 | ms_per_image |
|---|---|---|---|---|---|---|---|---|---|
| yolov1 | no_aug | 3 | 0.277 +- 0.055 | 0.061 +- 0.015 | 0.467 +- 0.064 | 0.283 +- 0.129 | 0.319 +- 0.052 | 0.084 +- 0.011 | 12.581 +- 0.406 |
| yolov1 | default_aug | 3 | 0.266 +- 0.040 | 0.076 +- 0.016 | 0.504 +- 0.114 | 0.215 +- 0.057 | 0.323 +- 0.062 | 0.100 +- 0.018 | 12.341 +- 0.495 |
| yolo11n | no_aug | 3 | 0.922 +- 0.023 | 0.660 +- 0.008 | 0.902 +- 0.051 | 0.863 +- 0.014 | 0.984 +- 0.003 | 0.720 +- 0.003 | 9.814 +- 1.559 |
| yolo11n | default_aug | 3 | 0.968 +- 0.009 | 0.764 +- 0.008 | 0.898 +- 0.034 | 0.913 +- 0.021 | 0.994 +- 0.007 | 0.792 +- 0.008 | 8.964 +- 0.113 |

## RQ2 - augmentation (no_aug -> default_aug)
* test_map50: yolov1/no_aug 0.277 -> yolov1/default_aug 0.266 (difference -0.011; unclear: per-seed ranges overlap; n=3 vs 3)
* test_map5095: yolov1/no_aug 0.061 -> yolov1/default_aug 0.076 (difference +0.015; unclear: per-seed ranges overlap; n=3 vs 3)
* test_recall: yolov1/no_aug 0.283 -> yolov1/default_aug 0.215 (difference -0.068; unclear: per-seed ranges overlap; n=3 vs 3)
* test_map50: yolo11n/no_aug 0.922 -> yolo11n/default_aug 0.968 (difference +0.046; clear: per-seed ranges do not overlap; n=3 vs 3)
* test_map5095: yolo11n/no_aug 0.660 -> yolo11n/default_aug 0.764 (difference +0.104; clear: per-seed ranges do not overlap; n=3 vs 3)
* test_recall: yolo11n/no_aug 0.863 -> yolo11n/default_aug 0.913 (difference +0.050; clear: per-seed ranges do not overlap; n=3 vs 3)

## RQ1 - YOLOv1 -> YOLO11n under identical conditions
* test_map50: yolov1/no_aug 0.277 -> yolo11n/no_aug 0.922 (difference +0.645; clear: per-seed ranges do not overlap; n=3 vs 3)
* test_map5095: yolov1/no_aug 0.061 -> yolo11n/no_aug 0.660 (difference +0.599; clear: per-seed ranges do not overlap; n=3 vs 3)
* test_map50: yolov1/default_aug 0.266 -> yolo11n/default_aug 0.968 (difference +0.702; clear: per-seed ranges do not overlap; n=3 vs 3)
* test_map5095: yolov1/default_aug 0.076 -> yolo11n/default_aug 0.764 (difference +0.688; clear: per-seed ranges do not overlap; n=3 vs 3)
