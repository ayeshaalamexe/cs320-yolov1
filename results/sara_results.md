# Experiments summary (Sara Ilyas - Experiments lead)

Dataset: Penn-Fudan, team split 119 / 25 / 26. Models: YOLOv1 (ResNet-34 backbone, Ayesha) and YOLO11n, both trained with
default augmentation, seed 0, via Hassaan's `unified_models` recipe. Scorer, NMS and thresholds: team protocol (`unified_eval`).
All settings (confidence, input size) were chosen on the **val** split; the **test** split was scored once.

## Ablation 1 - confidence threshold (val, 448 px, IoU 0.5)
| conf | YOLO11n_precision | YOLOv1_precision | YOLO11n_recall | YOLOv1_recall | YOLO11n_f1 | YOLOv1_f1 |
|---|---|---|---|---|---|---|
| 0.010 | 0.720 | 0.044 | 0.982 | 0.836 | 0.831 | 0.083 |
| 0.050 | 0.930 | 0.067 | 0.964 | 0.800 | 0.946 | 0.124 |
| 0.100 | 0.964 | 0.120 | 0.964 | 0.727 | 0.964 | 0.207 |
| 0.150 | 1.000 | 0.189 | 0.964 | 0.636 | 0.981 | 0.292 |
| 0.250 | 1.000 | 0.400 | 0.909 | 0.327 | 0.952 | 0.360 |
| 0.350 | 1.000 | 0.833 | 0.909 | 0.091 | 0.952 | 0.164 |
| 0.500 | 1.000 | 1.000 | 0.891 | 0.018 | 0.942 | 0.036 |
| 0.650 | 1.000 | 0.000 | 0.836 | 0.000 | 0.911 | 0.000 |
| 0.800 | 1.000 | 0.000 | 0.782 | 0.000 | 0.878 | 0.000 |
| 0.900 | 1.000 | 0.000 | 0.255 | 0.000 | 0.406 | 0.000 |

Best val F1: YOLOv1 at conf 0.25, YOLO11n at conf 0.25.

## Ablation 2a - network input size, YOLO11n (val)
| imgsz | map50 | map5095 | precision | recall | ms_per_image | fps |
|---|---|---|---|---|---|---|
| 320 | 0.992 | 0.811 | 1.000 | 0.909 | 126.782 | 7.888 |
| 384 | 0.989 | 0.814 | 1.000 | 0.927 | 104.162 | 9.600 |
| 448 | 0.991 | 0.789 | 1.000 | 0.909 | 123.308 | 8.110 |
| 512 | 0.992 | 0.816 | 0.981 | 0.945 | 108.454 | 9.221 |
| 640 | 0.997 | 0.781 | 1.000 | 0.964 | 154.723 | 6.463 |

Best val mAP@0.5:0.95 at 512 px (0.816; at 448 px: 0.789).

## Ablation 2b - low-resolution robustness, both models (val)
Image downscaled to eff x eff, then upscaled to 448 (YOLOv1 only accepts 448 px input because of its 7x7 fully-connected head).
| model | eff_res | map50 | map5095 | precision | recall |
|---|---|---|---|---|---|
| YOLOv1 | 128 | 0.291 | 0.072 | 0.317 | 0.345 |
| YOLO11n | 128 | 0.884 | 0.647 | 0.941 | 0.873 |
| YOLOv1 | 192 | 0.307 | 0.083 | 0.267 | 0.291 |
| YOLO11n | 192 | 0.904 | 0.693 | 0.960 | 0.873 |
| YOLOv1 | 256 | 0.344 | 0.082 | 0.338 | 0.400 |
| YOLO11n | 256 | 0.914 | 0.701 | 0.941 | 0.873 |
| YOLOv1 | 320 | 0.350 | 0.082 | 0.345 | 0.364 |
| YOLO11n | 320 | 0.923 | 0.701 | 0.923 | 0.873 |
| YOLOv1 | 384 | 0.366 | 0.090 | 0.351 | 0.364 |
| YOLO11n | 384 | 0.940 | 0.721 | 0.923 | 0.873 |
| YOLOv1 | 448 | 0.347 | 0.095 | 0.400 | 0.327 |
| YOLO11n | 448 | 0.991 | 0.789 | 1.000 | 0.909 |

mAP@0.5 goes from 0.347 (448 px) to 0.291 (128 px effective) for YOLOv1 and from 0.991 to 0.884 for YOLO11n.

## Final test results (test split, scored once)
| model | setting | imgsz | conf | precision | recall | f1 | map50 | map5095 | ms_per_image |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv1 | default (conf 0.25) | 448 | 0.250 | 0.382 | 0.178 | 0.243 | 0.189 | 0.056 | 699.042 |
| YOLOv1 | tuned on val | 448 | 0.250 | 0.382 | 0.178 | 0.243 | 0.189 | 0.056 | 699.042 |
| YOLO11n | default (448, conf 0.25) | 448 | 0.250 | 0.952 | 0.822 | 0.882 | 0.947 | 0.766 | 82.684 |
| YOLO11n | tuned on val | 512 | 0.250 | 0.938 | 0.822 | 0.876 | 0.955 | 0.742 | 94.927 |

## Limitations
* 25 val / 26 test images (73 test pedestrians), one seed: small differences are not evidence.
* YOLOv1 input size cannot be changed without retraining, so its size study is the low-resolution probe (2b), not a native size sweep.
* YOLO11n was trained at 448 px and evaluated at other sizes without retraining.
