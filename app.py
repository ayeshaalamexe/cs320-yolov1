"""Pedestrian Detection demo: YOLOv1 (ResNet-34) vs YOLO11n on Penn-Fudan.
Repo root mein rakhein (cs320-yolov1/app.py). Training ya Colab ki zaroorat nahi.
Run:  streamlit run app.py
"""
import io, os, time, zipfile, urllib.request
import numpy as np, pandas as pd, torch, streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

from yolotools import unified_models as um
from yolotools import unified_eval as ev
from yolotools.nms import postprocess_yolov1
from yolotools.yolo_dataset import read_yolo_label
from yolotools.boxes import xywh_to_xyxy

REPO = os.path.dirname(os.path.abspath(__file__))
RES = f'{REPO}/results'
W_DIR = f'{REPO}/weights'
V1_W = f'{W_DIR}/yolov1_default_aug_seed0_best.pt'
Y_W = f'{W_DIR}/yolo11n_default_aug_seed0_best.pt'
PF_DIR = f'{REPO}/data/PennFudanPed'
NMS, MAXDET = ev.PROTOCOL['nms_iou'], ev.PROTOCOL['max_det']
SIZES = [320, 384, 448, 512, 640]

st.set_page_config(page_title='Pedestrian Detection: YOLOv1 vs YOLO11n', layout='wide')

missing = [p for p in (V1_W, Y_W) if not os.path.exists(p)]
if missing:
    st.error('Weights nahi milin. Drive ke yolo_project_sara folder se yeh files repo ke weights/ folder mein rakhein:\n\n'
             + '\n'.join(f'- {os.path.basename(p)}' for p in missing))
    st.stop()

@st.cache_resource(show_spinner='Models load ho rahe hain...')
def load_models():
    v1 = um.YOLOv1(7, 2, 1, pretrained=False)
    ck = torch.load(V1_W, map_location='cpu', weights_only=False)
    v1.load_state_dict(ck['model'] if 'model' in ck else ck)
    return v1.eval(), YOLO(Y_W)

@st.cache_data
def load_tables():
    rd = lambda f: pd.read_csv(f'{RES}/{f}')
    team = f'{RES}/unified/unified_summary.csv'
    return dict(conf=rd('ablation_confidence_val.csv'), size=rd('ablation_imgsz_yolo11n_val.csv'),
                grid=rd('ablation_imgsz_x_conf_yolo11n_val.csv'), res=rd('ablation_low_resolution_val.csv'),
                test=rd('final_test_results.csv'),
                team=pd.read_csv(team) if os.path.exists(team) else pd.read_csv(f'{REPO}/unified_summary.csv'))

@st.cache_resource(show_spinner='Penn-Fudan test images download ho rahi hain (sirf pehli dafa)...')
def load_test_set():
    if not os.path.isdir(f'{PF_DIR}/PNGImages'):
        os.makedirs(os.path.dirname(PF_DIR), exist_ok=True)
        data = urllib.request.urlopen('https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip').read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(os.path.dirname(PF_DIR))
    lab = f'{REPO}/PennFudanYOLO/labels/test'
    gts = []
    for f in sorted(os.listdir(lab)):
        path = f'{PF_DIR}/PNGImages/{f[:-4]}.png'
        W, H = Image.open(path).size
        _, xywh = read_yolo_label(f'{lab}/{f}')
        gts.append(dict(name=f[:-4] + '.png', path=path, boxes=xywh_to_xyxy(xywh) * np.array([W, H, W, H])))
    return gts

v1_model, y_model = load_models()
T = load_tables()
BEST_CONF = T['conf'].loc[T['conf'].groupby('model')['f1'].idxmax()].set_index('model')['conf'].to_dict()
BEST_SIZE = int(T['size'].sort_values('map5095', ascending=False).iloc[0]['imgsz'])
g = T['grid'][T['grid'].imgsz == BEST_SIZE]
DEF_CONF = float(g.loc[g.f1.idxmax(), 'conf'])

def draw(im, boxes, scores, thr, color, w=3):
    out = im.copy(); d = ImageDraw.Draw(out); n = 0
    for b, s in zip(boxes, scores):
        if s >= thr:
            n += 1
            d.rectangle([float(v) for v in b], outline=color, width=w)
            d.text((float(b[0]) + 3, float(b[1]) + 2), f'{float(s):.2f}', fill=color)
    return out, n

@torch.no_grad()
def run_v1(im, conf, eff=448):
    W, H = im.size
    x = im.resize((eff, eff), Image.BILINEAR) if eff < 448 else im
    x = x.resize((448, 448), Image.BILINEAR)
    t = torch.from_numpy(np.array(x)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t0 = time.time(); out = v1_model(t); ms = (time.time() - t0) * 1000
    d = postprocess_yolov1(out.float().numpy()[0], um.B, um.C, conf, NMS, MAXDET)
    return d['boxes'] * np.array([W, H, W, H]), d['scores'], ms

def run_y(im, conf, imgsz, eff=448):
    W, H = im.size
    if eff < 448:
        src = im.resize((eff, eff), Image.BILINEAR).resize((448, 448), Image.BILINEAR); k = np.array([W / 448, H / 448] * 2)
    else:
        src, k = im, np.ones(4)
    r = y_model.predict(src, imgsz=int(imgsz), conf=conf, iou=NMS, max_det=MAXDET, device='cpu', verbose=False)[0]
    return r.boxes.xyxy.numpy() * k, r.boxes.conf.numpy(), float(r.speed['inference'])

def fig(path, caption=None):
    if os.path.exists(path): st.image(path, caption=caption, use_container_width=True)

def qa_md():
    dc, ds, dr = T['conf'], T['size'], T['res']
    at = lambda m, c, col: float(dc[(dc.model == m) & np.isclose(dc.conf, c)][col].iloc[0])
    L = ['**What happens when the confidence threshold goes up? (val, 448 px)**']
    for m in ['YOLOv1', 'YOLO11n']:
        L.append(f"- {m}: at conf 0.05, precision {at(m, .05, 'precision'):.2f} and recall {at(m, .05, 'recall'):.2f}; "
                 f"at conf 0.90, precision {at(m, .90, 'precision'):.2f} and recall {at(m, .90, 'recall'):.2f}. "
                 f"Best F1 at conf {BEST_CONF[m]:g}.")
    lo, hi = ds.iloc[0], ds.iloc[-1]
    L += ['**Effect of input size? (YOLO11n, val)**',
          f"- {int(lo.imgsz)} px: mAP50-95 {lo.map5095:.3f}, {lo.ms_per_image:.1f} ms. {int(hi.imgsz)} px: mAP50-95 "
          f"{hi.map5095:.3f}, {hi.ms_per_image:.1f} ms. Best size: {BEST_SIZE} px.",
          '**Robustness at low resolution? (mAP@0.5, val)**']
    e = int(dr.eff_res.min())
    for m in ['YOLOv1', 'YOLO11n']:
        a = dr[(dr.model == m) & (dr.eff_res == 448)].map50.iloc[0]; z = dr[(dr.model == m) & (dr.eff_res == e)].map50.iloc[0]
        L.append(f'- {m}: {a:.3f} at 448 px, {z:.3f} at {e} px effective.')
    L += ['**Final test result:** see the Test results tab (settings chosen on val, test scored once).',
          '**Limitations:** 26 test images, 1 seed. YOLOv1 only accepts 448 px input (7x7 fully-connected head), '
          'so the low-resolution test was used for it instead of a size sweep.']
    return '\n\n'.join(L)

st.title('Pedestrian Detection: Original YOLO vs Modern YOLO (Penn-Fudan)')
st.caption('ANN, CS-320. Ayesha Alam, Sara Ilyas, Hassaan Adil. Sara: confidence threshold and input size ablation, and demo.')
tabs = st.tabs(['Live demo', 'Test set browser', 'Confidence ablation', 'Image size ablation',
                'Test results', 'Team results (RQ1, RQ2)', 'Q&A'])

with tabs[0]:
    c1, c2 = st.columns([1, 2])
    with c1:
        up = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])
        mc = st.radio('Model', ['Both', 'YOLOv1', 'YOLO11n'], horizontal=True)
        conf = st.slider('Confidence threshold', 0.01, 0.95, DEF_CONF, 0.01)
        imgsz = st.selectbox('YOLO11n input size (px)', SIZES, index=SIZES.index(BEST_SIZE))
        eff = st.slider('Low-resolution test (448 = off)', 128, 448, 448, 32)
    with c2:
        if up is None:
            st.info('Upload an image with pedestrians to compare the two models.')
        else:
            im = Image.open(up).convert('RGB'); cols = st.columns(2)
            if mc in ('Both', 'YOLOv1'):
                b, s, ms = run_v1(im, conf, eff); o, n = draw(im, b, s, conf, 'red')
                cols[0].image(o, caption=f'YOLOv1 (red): {n} pedestrian(s), {ms:.0f} ms, input fixed 448 px')
            if mc in ('Both', 'YOLO11n'):
                b, s, ms = run_y(im, conf, imgsz, eff); o, n = draw(im, b, s, conf, 'blue')
                cols[1].image(o, caption=f'YOLO11n (blue): {n} pedestrian(s), {ms:.0f} ms, input {imgsz} px')

with tabs[1]:
    try:
        GTS = load_test_set()
    except Exception as e:
        GTS = None; st.error(f'Test images load nahi huin ({e}). Internet check karein.')
    if GTS:
        a, b_, c_ = st.columns(3)
        i = a.slider('Test image number', 0, len(GTS) - 1, 0)
        c = b_.slider('Confidence threshold ', 0.01, 0.95, DEF_CONF, 0.01)
        sz = c_.selectbox('YOLO11n input size ', SIZES, index=SIZES.index(BEST_SIZE))
        g = GTS[i]; im = Image.open(g['path']).convert('RGB'); cols = st.columns(2); ns = []
        for col, name, color, res in [(cols[0], 'YOLOv1', 'red', run_v1(im, c)), (cols[1], 'YOLO11n', 'blue', run_y(im, c, sz))]:
            o, _ = draw(im, g['boxes'], np.ones(len(g['boxes'])), 0.0, 'lime', 2)
            o, n = draw(o, res[0], res[1], c, color); ns.append(n); col.image(o, caption=name)
        st.write(f"{g['name']}: ground truth {len(g['boxes'])}, YOLOv1 {ns[0]}, YOLO11n {ns[1]} (green = ground truth)")

with tabs[2]:
    st.dataframe(T['conf'].round(3), use_container_width=True)
    fig(f'{RES}/conf_sweep_prf.png'); fig(f'{RES}/conf_pr_tradeoff.png')

with tabs[3]:
    st.dataframe(T['size'].round(3), use_container_width=True)
    fig(f'{RES}/imgsz_map_and_speed.png'); fig(f'{RES}/f1_heatmap_size_conf.png'); fig(f'{RES}/accuracy_vs_speed.png')
    st.subheader('Low-resolution robustness (val)')
    st.dataframe(T['res'].round(3), use_container_width=True); fig(f'{RES}/low_resolution_robustness.png')

with tabs[4]:
    st.caption('Final test results (test split, scored once)')
    st.dataframe(T['test'].round(3), use_container_width=True)
    fig(f'{RES}/demo_test_detections.png')

with tabs[5]:
    st.caption('YOLOv1 vs YOLO11n, with and without augmentation (3 seeds, mean ± std)')
    st.dataframe(T['team'], use_container_width=True)
    fig(f'{RES}/unified/figures/unified_bars.png')

with tabs[6]:
    st.markdown(qa_md())
