"""Live pedestrian demo. Repo folder mein rakhein. Run: streamlit run app_live.py"""
import os
import numpy as np, pandas as pd, torch, streamlit as st, plotly.express as px
from PIL import Image, ImageDraw
from ultralytics import YOLO
from yolotools import unified_models as um, unified_eval as ev
from yolotools.nms import postprocess_yolov1
from yolotools.yolo_dataset import read_yolo_label
from yolotools.boxes import xywh_to_xyxy

REPO = os.path.dirname(os.path.abspath(__file__))
V1_W = f'{REPO}/weights/yolov1_default_aug_seed0_best.pt'
Y_W = f'{REPO}/weights/yolo11n_default_aug_seed0_best.pt'
COL = {'YOLOv1': '#ef4444', 'YOLO11n': '#3b82f6'}
st.set_page_config(page_title='Pedestrian Detection Live', layout='wide')

if not (os.path.exists(V1_W) and os.path.exists(Y_W)):
    st.error('weights/ folder mein dono .pt files rakhein.'); st.stop()

@st.cache_resource
def models():
    v1 = um.YOLOv1(7, 2, 1, pretrained=False)
    ck = torch.load(V1_W, map_location='cpu', weights_only=False)
    v1.load_state_dict(ck.get('model', ck))
    return v1.eval(), YOLO(Y_W)

@st.cache_data(show_spinner='Detect ho raha hai...')
def detect(file, name, size, res):
    """Saare boxes (conf 0.01 se upar), original pixels mein."""
    v1, yolo = models()
    file.seek(0)
    im = Image.open(file).convert('RGB'); W, H = im.size
    src = im if res >= 448 else im.resize((res, res)).resize((448, 448))
    back = np.ones(4) if res >= 448 else np.array([W / 448, H / 448] * 2)
    if name == 'YOLOv1':
        x = torch.from_numpy(np.array(src.resize((448, 448)))).permute(2, 0, 1).float()[None] / 255
        with torch.no_grad():
            out = v1(x).numpy()[0]
        d = postprocess_yolov1(out, 2, 1, 0.01, ev.PROTOCOL['nms_iou'])
        return d['boxes'] * np.array([W, H, W, H]), d['scores']
    r = yolo.predict(src, imgsz=size, conf=0.01, iou=ev.PROTOCOL['nms_iou'], device='cpu', verbose=False)[0]
    return r.boxes.xyxy.numpy() * back, r.boxes.conf.numpy()

def truth(filename, W, H):
    """Test set image ho to asal boxes, warna None."""
    p = f"{REPO}/PennFudanYOLO/labels/test/{os.path.splitext(filename)[0]}.txt"
    if not os.path.exists(p):
        return None
    return xywh_to_xyxy(read_yolo_label(p)[1]) * np.array([W, H, W, H])

st.title('Pedestrian Detection: YOLOv1 vs YOLO11n')
with st.sidebar:
    files = st.file_uploader('Images upload karein', type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
    conf = st.slider('1. Confidence threshold', 0.05, 0.95, 0.25, 0.05)
    size = st.select_slider('2. Input size (YOLO11n)', [320, 384, 448, 512, 640], 448)
    res = st.slider('3. Image resolution (kam = dhundli)', 128, 448, 448, 64)

live, rq = st.tabs(['Live demo', 'Research answers'])
with live:
    if not files:
        st.info('Left side se ek ya zyada images upload karein.')
    rows = []
    for f in files or []:
        f.seek(0); im = Image.open(f).convert('RGB'); gt = truth(f.name, *im.size)
        st.subheader(f.name)
        for col, m in zip(st.columns(2), COL):
            boxes, sc = detect(f, m, size, res)
            keep = sc >= conf
            out = im.copy(); d = ImageDraw.Draw(out)
            for g in (gt if gt is not None else []):
                d.rectangle(g.tolist(), outline='lime', width=2)
            for b, s in zip(boxes[keep], sc[keep]):
                d.rectangle([float(v) for v in b], outline=COL[m], width=3)
                d.text((float(b[0]) + 3, float(b[1]) + 2), f'{s:.2f}', fill=COL[m])
            note = f'{int(keep.sum())} detected'
            row = dict(image=f.name, model=m, detected=int(keep.sum()), top_confidence=float(sc.max()) if len(sc) else 0.0)
            if gt is not None:
                p, r = ev.precision_recall([dict(boxes=boxes, scores=sc)], [dict(boxes=gt)], conf)
                row.update(precision=p, recall=r)
                note += f', asal {len(gt)}, precision {p:.2f}, recall {r:.2f}'
            rows.append(row)
            col.image(out, caption=f'{m}: {note}', use_container_width=True)
    if rows:
        df = pd.DataFrame(rows)
        y = st.radio('Graph', [c for c in ['detected', 'top_confidence', 'precision', 'recall'] if c in df], horizontal=True)
        st.plotly_chart(px.bar(df, x='image', y=y, color='model', barmode='group', color_discrete_map=COL), use_container_width=True)
        st.dataframe(df, use_container_width=True)

with rq:
    st.caption('Test set (26 images), 3 runs ka average. Yeh saved training results hain, sliders se nahi badalte.')
    t = pd.read_csv(f'{REPO}/unified_summary.csv')
    for c in ['test_map50', 'test_map5095', 'test_recall']:
        t[c] = t[c].str.split().str[0].astype(float)
    v = t.set_index(['model', 'variant'])['test_map50']
    st.subheader('RQ1: Kya YOLO11n original YOLO se behtar hai?')
    st.success(f"Yes. Augmentation ke saath test mAP@0.5: YOLOv1 {v['yolov1', 'default_aug']:.3f}, YOLO11n {v['yolo11n', 'default_aug']:.3f}. "
               "(Note: YOLO11n is COCO-pretrained, and our YOLOv1 uses a ResNet-34 backbone.)")
    st.subheader('RQ2: Does data augmentation help?')
    st.success(f"YOLO11n: yes, {v['yolo11n', 'no_aug']:.3f} to {v['yolo11n', 'default_aug']:.3f}. "
               f"YOLOv1: no clear effect, {v['yolov1', 'no_aug']:.3f} to {v['yolov1', 'default_aug']:.3f}; the runs overlap.")
    m = st.selectbox('Metric', ['test_map50', 'test_map5095', 'test_recall'])
    st.plotly_chart(px.bar(t, x='model', y=m, color='variant', barmode='group'), use_container_width=True)
