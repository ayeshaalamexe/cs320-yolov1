"""Pedestrian Detection demo: YOLOv1 vs YOLO11n. Run: python -m streamlit run app.py"""
import io, os
import numpy as np, pandas as pd, torch, streamlit as st, plotly.express as px
from PIL import Image, ImageDraw
from ultralytics import YOLO
from yolotools import unified_models as um
from yolotools.nms import postprocess_yolov1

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

st.title('Pedestrian Detection: YOLOv1 vs YOLO11n')
st.caption('ANN (CS-320). Ayesha Alam, Sara Ilyas, Hassaan Adil. Dataset: Penn-Fudan.')
up = st.file_uploader('Upload a test image (used by all three functions)', type=['png', 'jpg', 'jpeg'])
data = up.getvalue() if up else None
t1, t2, t3, t4 = st.tabs(['1. Detection', '2. Confidence threshold', '3. Input size', 'Research questions'])

with t1:
    st.write('Finds pedestrians in the image and compares the two models.')
    if data:
        thr = st.slider('Confidence', 0.05, 0.95, 0.25, 0.05)
        for c, m in zip(st.columns(2), COL):
            im, n = draw(data, *detect(data, m), thr, COL[m])
            c.image(im, caption=f'{m}: {n} pedestrian(s)', use_container_width=True)
    else:
        st.info('Upload an image to start.')

with t2:
    st.write('Shows how the confidence threshold changes what is detected.')
    if data:
        ts = np.round(np.arange(0.05, 0.96, 0.05), 2)
        d = pd.DataFrame([dict(model=m, threshold=t, detections=int((detect(data, m)[1] >= t).sum()))
                          for m in COL for t in ts])
        chart(px.line(d, x='threshold', y='detections', color='model', color_discrete_map=COL,
                      markers=True, title='This image: detections at each threshold'), 'a')
    val = pd.read_csv(f'{RES}/ablation_confidence_val.csv')
    y = st.radio('Validation set metric', ['f1', 'precision', 'recall'], horizontal=True)
    chart(px.line(val, x='conf', y=y, color='model', color_discrete_map=COL, markers=True), 'b')

with t3:
    st.write('Shows how image size changes YOLO11n. YOLOv1 accepts only 448 px, so it is tested with reduced image quality instead.')
    if data:
        size = st.select_slider('YOLO11n input size (px)', SIZES, 448)
        low = st.slider('Image quality for both models (px, 448 = original)', 128, 448, 448, 64)
        for c, m in zip(st.columns(2), COL):
            im, n = draw(data, *detect(data, m, size, low), 0.25, COL[m])
            c.image(im, caption=f'{m}: {n} pedestrian(s) at confidence 0.25', use_container_width=True)
        d = pd.DataFrame([dict(size=z, top_confidence=float(max(detect(data, 'YOLO11n', z)[1], default=0))) for z in SIZES])
        chart(px.line(d, x='size', y='top_confidence', markers=True, title='This image: highest confidence at each size'), 'c')
    sz = pd.read_csv(f'{RES}/ablation_imgsz_yolo11n_val.csv')
    y = st.radio('Validation set metric ', ['map5095', 'map50', 'ms_per_image'], horizontal=True)
    chart(px.line(sz, x='imgsz', y=y, markers=True), 'd')

with t4:
    st.subheader('RQ1. How does YOLO11n compare with the original YOLO (YOLOv1)?')
    st.success('YOLO11n is much better. Test mAP@0.5 with augmentation (mean of 3 runs): YOLO11n 0.968, YOLOv1 0.266.')
    st.caption('YOLO11n is COCO-pretrained; our YOLOv1 uses a ResNet-34 backbone.')
    st.subheader('RQ2. Does data augmentation improve performance?')
    st.success('YOLO11n: yes, mAP@0.5 rose from 0.922 to 0.968. YOLOv1: no clear effect (0.277 to 0.266).')
    st.subheader('Ablation: which confidence threshold works best?')
    st.success('On the validation set, best F1 was at 0.25 for YOLOv1 (0.36) and 0.15 for YOLO11n (0.98).')
    st.subheader('Ablation: does a larger input size help YOLO11n?')
    st.success('Only slightly. On the test set, 512 px against 448 px: mAP@0.5 0.955 against 0.948, '
               'but mAP@0.5:0.95 fell from 0.766 to 0.742.')
    t = pd.read_csv(f'{REPO}/unified_summary.csv')
    t['test_map50'] = t['test_map50'].str.split().str[0].astype(float)
    chart(px.bar(t, x='model', y='test_map50', color='variant', barmode='group'), 'e')
