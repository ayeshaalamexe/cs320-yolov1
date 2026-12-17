"""Pedestrian Detection demo: YOLOv1 vs YOLO11n. Run: python -m streamlit run app.py"""
import io, os
import numpy as np, pandas as pd, torch, streamlit as st, plotly.express as px
from PIL import Image, ImageDraw
from ultralytics import YOLO
from yolotools import unified_models as um
from yolotools.nms import postprocess_yolov1
from yolotools.yolo_dataset import read_yolo_label
from yolotools.boxes import xywh_to_xyxy

REPO = os.path.dirname(os.path.abspath(__file__))
V1_W = f'{REPO}/weights/yolov1_default_aug_seed0_best.pt'
Y_W = f'{REPO}/weights/yolo11n_default_aug_seed0_best.pt'
RES = f'{REPO}/results'
COL = {'YOLOv1': '#ef4444', 'YOLO11n': '#3b82f6'}
SIZES = [320, 384, 448, 512, 640]

st.set_page_config(page_title='Pedestrian Detection', layout='wide')
if not (os.path.exists(V1_W) and os.path.exists(Y_W)):
    st.error('Model weights not found. Put both .pt files in the weights/ folder.'); st.stop()

@st.cache_resource
def models():
    v1 = um.YOLOv1(7, 2, 1, pretrained=False)
    ck = torch.load(V1_W, map_location='cpu', weights_only=False)
    v1.load_state_dict(ck.get('model', ck))
    return v1.eval(), YOLO(Y_W)

@st.cache_data(show_spinner='Running the model...')
def detect(data, name, size=448, low=448):
    """All boxes above confidence 0.01, in original pixels."""
    v1, yolo = models()
    im = Image.open(io.BytesIO(data)).convert('RGB'); W, H = im.size
    src, back = im, np.ones(4)
    if low < 448:
        src = im.resize((low, low)).resize((448, 448)); back = np.array([W / 448, H / 448] * 2)
    if name == 'YOLOv1':
        x = torch.from_numpy(np.array(src.resize((448, 448)))).permute(2, 0, 1).float()[None] / 255
        with torch.no_grad():
            d = postprocess_yolov1(v1(x).numpy()[0], 2, 1, 0.01, 0.6)
        return d['boxes'] * np.array([W, H, W, H]), d['scores']
    r = yolo.predict(src, imgsz=size, conf=0.01, iou=0.6, device='cpu', verbose=False)[0]
    return r.boxes.xyxy.numpy() * back, r.boxes.conf.numpy()

def draw(data, boxes, scores, thr, color):
    im = Image.open(io.BytesIO(data)).convert('RGB'); d = ImageDraw.Draw(im); n = 0
    for b, s in zip(boxes, scores):
        if s >= thr:
            n += 1
            d.rectangle([float(v) for v in b], outline=color, width=3)
            d.text((float(b[0]) + 3, float(b[1]) + 2), f'{s:.2f}', fill=color)
    return im, n

def chart(fig, key):
    st.plotly_chart(fig, use_container_width=True, key=key)

def truth(f):
    """Ground-truth boxes for a Penn-Fudan test image, else None."""
    p = f"{REPO}/PennFudanYOLO/labels/test/{os.path.splitext(f.name)[0]}.txt"
    if not os.path.exists(p):
        return None
    W, H = Image.open(io.BytesIO(f.getvalue())).size
    return xywh_to_xyxy(read_yolo_label(p)[1]) * np.array([W, H, W, H])

def matched(boxes, scores, gt, thr):
    """Number of correct detections (IoU >= 0.5, one per person)."""
    free, hit = list(gt), 0
    for i in np.argsort(-scores):
        if scores[i] < thr or not free:
            continue
        g, b = np.array(free), boxes[i]
        wh = np.clip(np.minimum(g[:, 2:], b[2:]) - np.maximum(g[:, :2], b[:2]), 0, None)
        inter = wh[:, 0] * wh[:, 1]
        iou = inter / ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
        if iou.max() >= 0.5:
            hit += 1; free.pop(int(iou.argmax()))
    return hit

def score(files, name, thr, size, low):
    """Live metrics for the uploaded images at one setting."""
    found = tp = pred = total = 0
    for f in files:
        b, sc = detect(f.getvalue(), name, size, low)
        n = int((sc >= thr).sum()); found += n
        gt = truth(f)
        if gt is not None:
            tp += matched(b, sc, gt, thr); pred += n; total += len(gt)
    out = dict(model=name, detections=found)
    if total:
        p, r = tp / max(pred, 1), tp / total
        out.update(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))
    return out

def line(rows, x, y, now, title, key):
    f = px.line(pd.DataFrame(rows), x=x, y=y, color='model', color_discrete_map=COL, markers=True, title=title)
    f.add_vline(x=now, line_dash='dash', annotation_text='current')
    chart(f, key)

st.title('Pedestrian Detection: YOLOv1 vs YOLO11n')
st.caption('ANN (CS-320). Ayesha Alam, Sara Ilyas, Hassaan Adil. Dataset: Penn-Fudan.')
with st.sidebar:
    files = st.file_uploader('Upload test images (keep the original file names)', type=['png', 'jpg', 'jpeg'],
                             accept_multiple_files=True)
    thr = st.slider('Confidence threshold', 0.05, 0.95, 0.25, 0.05)
    size = st.select_slider('YOLO11n input size (px)', SIZES, 448)
    low = st.slider('Image resolution (448 = original)', 128, 448, 448, 64)
if not files:
    st.info('Upload one or more test images from the sidebar. All graphs are built from them.'); st.stop()

now = pd.DataFrame([score(files, m, thr, size, low) for m in COL])
metrics = [c for c in ['f1', 'precision', 'recall', 'detections'] if c in now]
y = st.radio('Metric shown in all graphs', metrics, horizontal=True)

t1, t2, t3, t4 = st.tabs(['1. Detection', '2. Confidence threshold', '3. Input size and resolution', 'Research questions'])
with t1:
    chart(px.bar(now, x='model', y=y, color='model', color_discrete_map=COL, title=f'{y} at current settings'), 'a')
    for f in files:
        for c, m in zip(st.columns(2), COL):
            im, n = draw(f.getvalue(), *detect(f.getvalue(), m, size, low), thr, COL[m])
            c.image(im, caption=f'{f.name} | {m}: {n} pedestrian(s)', use_container_width=True)
with t2:
    ts = [round(float(v), 2) for v in np.arange(0.05, 0.96, 0.05)]
    line([dict(score(files, m, t, size, low), threshold=t) for m in COL for t in ts],
         'threshold', y, thr, f'{y} vs confidence threshold (size {size}, resolution {low})', 'b')
with t3:
    line([dict(score(files, 'YOLO11n', thr, z, low), size=z) for z in SIZES],
         'size', y, size, f'{y} vs YOLO11n input size (confidence {thr}, resolution {low})', 'c')
    line([dict(score(files, m, thr, size, r), resolution=r) for m in COL for r in range(128, 449, 64)],
         'resolution', y, low, f'{y} vs image resolution (confidence {thr}, size {size})', 'd')
with t4:
    st.write('Answers below update with your images and sliders.')
    a, b = now.iloc[0], now.iloc[1]
    st.subheader('RQ1. How does YOLO11n compare with the original YOLO (YOLOv1)?')
    best = 'Both models are equal' if a[y] == b[y] else f"{b['model'] if b[y] > a[y] else a['model']} is higher"
    st.success(f"Current {y}: YOLOv1 {a[y]:.2f}, YOLO11n {b[y]:.2f}. {best}.")
    st.caption('Full test set, mean of 3 runs (mAP@0.5): YOLOv1 0.266, YOLO11n 0.968.')
    st.subheader('RQ2. Does data augmentation improve performance?')
    st.success('YOLO11n: yes, mAP@0.5 rose from 0.922 to 0.968. YOLOv1: no clear effect (0.277 to 0.266).')
    st.caption('This is a training result, so sliders cannot change it.')
