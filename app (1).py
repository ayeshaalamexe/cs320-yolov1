"""Pedestrian Detection Lab: YOLOv1 (ResNet-34) vs YOLO11n on Penn-Fudan.
Interactive dark dashboard. Repo root mein rakhein (cs320-yolov1/app.py).
Run:  streamlit run app.py
Weights (weights/*.pt) na hon to bhi results tabs chalte hain; sirf live detection band hoti hai.
"""
import io, os, time, zipfile, urllib.request
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.abspath(__file__))
RES, W_DIR = f'{REPO}/results', f'{REPO}/weights'
V1_W = f'{W_DIR}/yolov1_default_aug_seed0_best.pt'
Y_W = f'{W_DIR}/yolo11n_default_aug_seed0_best.pt'
PF_DIR = f'{REPO}/data/PennFudanPed'
SIZES = [320, 384, 448, 512, 640]
C1, C2, CG = '#ff5c6c', '#4da3ff', '#2ee59d'      # YOLOv1, YOLO11n, ground truth
COL = {'YOLOv1': C1, 'YOLO11n': C2}

st.set_page_config(page_title='Pedestrian Detection Lab', page_icon='🚶', layout='wide')
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1400px}
h1,h2,h3{letter-spacing:-.3px}
.hero{background:linear-gradient(120deg,#1b2347 0%,#2a1f5c 55%,#0f3a5c 100%);border:1px solid #2c3766;
 border-radius:18px;padding:22px 28px;margin-bottom:14px}
.hero h1{margin:0;font-size:2rem}.hero p{margin:.3rem 0 0;color:#aab4d4}
.kpi{background:#131A2B;border:1px solid #243052;border-radius:14px;padding:14px 16px}
.kpi b{font-size:1.7rem;display:block}.kpi span{color:#93a0c4;font-size:.85rem}
.gap{background:#131A2B;border-left:4px solid #7C5CFF;border-radius:10px;padding:12px 16px;margin-bottom:10px}
.gap h4{margin:0 0 4px}.gap p{margin:0;color:#c9d2ea}
.stTabs [data-baseweb="tab"]{font-size:1rem;padding:8px 14px}
</style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- data (always available)
@st.cache_data
def load_tables():
    rd = lambda f: pd.read_csv(f'{RES}/{f}')
    team_p = f'{RES}/unified/unified_summary.csv'
    team = pd.read_csv(team_p if os.path.exists(team_p) else f'{REPO}/unified_summary.csv')
    return dict(conf=rd('ablation_confidence_val.csv'), size=rd('ablation_imgsz_yolo11n_val.csv'),
                grid=rd('ablation_imgsz_x_conf_yolo11n_val.csv'), res=rd('ablation_low_resolution_val.csv'),
                test=rd('final_test_results.csv'), team=team)

T = load_tables()
BEST_CONF = T['conf'].loc[T['conf'].groupby('model')['f1'].idxmax()].set_index('model')['conf'].to_dict()
BEST_SIZE = int(T['size'].sort_values('map5095', ascending=False).iloc[0]['imgsz'])
_g = T['grid'][T['grid'].imgsz == BEST_SIZE]
DEF_CONF = float(_g.loc[_g.f1.idxmax(), 'conf'])

def pm(s):
    a, b = str(s).split('+-'); return float(a), float(b)

def style(f, h=380):
    f.update_layout(template='plotly_dark', height=h, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#101626',
                    margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation='h', y=1.12))
    return f

# ---------------------------------------------------------------- models (optional)
MODELS_OK = os.path.exists(V1_W) and os.path.exists(Y_W)
if MODELS_OK:
    import torch
    from ultralytics import YOLO
    from yolotools import unified_models as um, unified_eval as ev
    from yolotools.nms import postprocess_yolov1
    from yolotools.yolo_dataset import read_yolo_label
    from yolotools.boxes import xywh_to_xyxy
    NMS, MAXDET = ev.PROTOCOL['nms_iou'], ev.PROTOCOL['max_det']

    @st.cache_resource(show_spinner='Models load ho rahe hain...')
    def load_models():
        v1 = um.YOLOv1(7, 2, 1, pretrained=False)
        ck = torch.load(V1_W, map_location='cpu', weights_only=False)
        v1.load_state_dict(ck['model'] if 'model' in ck else ck)
        return v1.eval(), YOLO(Y_W)

    @st.cache_resource(show_spinner='Penn-Fudan test images (sirf pehli dafa download)...')
    def load_test_set():
        if not os.path.isdir(f'{PF_DIR}/PNGImages'):
            os.makedirs(os.path.dirname(PF_DIR), exist_ok=True)
            data = urllib.request.urlopen('https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip').read()
            zipfile.ZipFile(io.BytesIO(data)).extractall(os.path.dirname(PF_DIR))
        lab, gts = f'{REPO}/PennFudanYOLO/labels/test', []
        for f in sorted(os.listdir(lab)):
            path = f'{PF_DIR}/PNGImages/{f[:-4]}.png'; W, H = Image.open(path).size
            _, xywh = read_yolo_label(f'{lab}/{f}')
            gts.append(dict(name=f[:-4] + '.png', path=path, boxes=xywh_to_xyxy(xywh) * np.array([W, H, W, H])))
        return gts

    v1_model, y_model = load_models()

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
            src = im.resize((eff, eff), Image.BILINEAR).resize((448, 448), Image.BILINEAR)
            k = np.array([W / 448, H / 448] * 2)
        else:
            src, k = im, np.ones(4)
        r = y_model.predict(src, imgsz=int(imgsz), conf=conf, iou=NMS, max_det=MAXDET, device='cpu', verbose=False)[0]
        return r.boxes.xyxy.numpy() * k, r.boxes.conf.numpy(), float(r.speed['inference'])

def draw(im, boxes, scores, thr, color, w=3):
    out = im.copy(); d = ImageDraw.Draw(out); n = 0
    for b, s in zip(boxes, scores):
        if s >= thr:
            n += 1; d.rectangle([float(v) for v in b], outline=color, width=w)
            d.text((float(b[0]) + 3, float(b[1]) + 2), f'{float(s):.2f}', fill=color)
    return out, n

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0

def match(gt, pb, ps, thr):
    keep = [i for i in np.argsort(-np.asarray(ps)) if ps[i] >= thr]; used = set(); tp = 0
    for i in keep:
        best, bj = 0.5, None
        for j, g in enumerate(gt):
            if j not in used and iou(pb[i], g) >= best: best, bj = iou(pb[i], g), j
        if bj is not None: used.add(bj); tp += 1
    return tp, len(keep) - tp, len(gt) - tp          # TP, FP, FN

def kpi(col, val, label, color='#E8ECF4'):
    col.markdown(f'<div class="kpi"><b style="color:{color}">{val}</b><span>{label}</span></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- header
st.markdown("""<div class="hero"><h1>🚶 Pedestrian Detection Lab: Original YOLO vs Modern YOLO</h1>
<p>ANN (CS-320) · Penn-Fudan · YOLOv1 (ResNet-34) vs YOLO11n · Ayesha Alam, Sara Ilyas, Hassaan Adil</p></div>""",
            unsafe_allow_html=True)
if not MODELS_OK:
    st.warning('weights/ folder mein dono .pt files nahi mili, is liye Live Lab aur Test Browser band hain. '
               'Baqi sab tabs (results, graphs, research answers) chal rahe hain.')

tabs = st.tabs(['🏠 Overview & Research Gaps', '🎯 Live Detection Lab', '🗂 Test Set Browser',
                '🧪 Ablation Explorer', '📊 Final & Team Results', '❓ Viva Q&A'])

# ---------------------------------------------------------------- derived numbers
ft = T['test']; v1t = ft[ft.model == 'YOLOv1'].iloc[-1]; ynt = ft[ft.model == 'YOLO11n'].iloc[-1]
dc, ds, dr, tm = T['conf'], T['size'], T['res'], T['team']
f1v = dc[dc.model == 'YOLOv1'].f1.max(); f1y = dc[dc.model == 'YOLO11n'].f1.max()
r_at = lambda m, e: float(dr[(dr.model == m) & (dr.eff_res == e)].map50.iloc[0])
lo_e = int(dr.eff_res.min())
tmx = {(r.model, r.variant): r for r in tm.itertuples()}
aug_gain = pm(tmx[('yolo11n', 'default_aug')].test_map5095)[0] - pm(tmx[('yolo11n', 'no_aug')].test_map5095)[0]
aug_gain1 = pm(tmx[('yolov1', 'default_aug')].test_map5095)[0] - pm(tmx[('yolov1', 'no_aug')].test_map5095)[0]

# ================================================================ TAB 0
with tabs[0]:
    st.subheader('Project kya hai?')
    st.markdown('Hum 1 purane model (**YOLOv1, 2015**) aur 1 naye model (**YOLO11n**) ko same dataset '
                '(**Penn-Fudan**, sirf pedestrians) par same rules ke saath compare karte hain: accuracy, speed, '
                'confidence threshold, input size, low quality images, aur augmentation.')
    k = st.columns(4)
    kpi(k[0], f'{ynt.map50:.2f} vs {v1t.map50:.2f}', 'Test mAP@0.5 (YOLO11n vs YOLOv1)', C2)
    kpi(k[1], f'{ynt.map5095:.2f} vs {v1t.map5095:.2f}', 'Test mAP@0.5:0.95', C2)
    kpi(k[2], f'{v1t.ms_per_image / ynt.ms_per_image:.0f}x', 'YOLO11n tez (ms/image)', CG)
    kpi(k[3], f'{BEST_SIZE}px · conf {BEST_CONF["YOLO11n"]:g}', 'YOLO11n best size · best threshold', '#ffcc4d')
    st.markdown('#### 🔎 Research gaps aur hamare jawab (sab numbers CSV se aa rahe hain)')
    gaps = [
        ('Gap 1: Kya modern YOLO original se sach mein behtar hai?',
         f'Haan. Test par mAP@0.5 {ynt.map50:.3f} vs {v1t.map50:.3f}, mAP@0.5:0.95 {ynt.map5095:.3f} vs {v1t.map5095:.3f}, '
         f'aur {v1t.ms_per_image / ynt.ms_per_image:.1f}x tez ({ynt.ms_per_image:.0f} ms vs {v1t.ms_per_image:.0f} ms).'),
        ('Gap 2: Confidence threshold ka kitna asar hai?',
         f'YOLOv1 ka best F1 sirf {f1v:.2f} (conf {BEST_CONF["YOLOv1"]:g}) aur threshold par bohat dependent. '
         f'YOLO11n ka best F1 {f1y:.2f} (conf {BEST_CONF["YOLO11n"]:g}) aur ek lambi range mein stable.'),
        ('Gap 3: Bara input size zaroori hai?',
         f'Nahi. YOLO11n mAP@0.5 sab sizes par ~0.99 hai. Best mAP@0.5:0.95 size {BEST_SIZE}px par, '
         f'jab ke {int(ds.imgsz.max())}px sab se slow hai ({ds.ms_per_image.max():.0f} ms).'),
        ('Gap 4: Kharab quality images par kya hota hai?',
         f'YOLO11n mAP@0.5 {r_at("YOLO11n", 448):.2f} se {r_at("YOLO11n", lo_e):.2f} ({lo_e}px) tak thora girta hai. '
         f'YOLOv1 pehle hi kamzor hai ({r_at("YOLOv1", 448):.2f} → {r_at("YOLOv1", lo_e):.2f}).'),
        ('Gap 5: Kya augmentation madad karta hai? (3 seeds)',
         f'YOLO11n mAP@0.5:0.95 mein {aug_gain:+.3f}. YOLOv1 mein {aug_gain1:+.3f}, yani koi saaf faida nahi aur '
         'variance bara hai.')]
    for t_, b_ in gaps:
        st.markdown(f'<div class="gap"><h4>{t_}</h4><p>{b_}</p></div>', unsafe_allow_html=True)
    st.info('**Limitations:** chota test set (26 images), Sara ke ablations 1 seed par, team results 3 seeds par. '
            'YOLOv1 sirf 448px leta hai (7x7 fully-connected head), is liye uske liye size sweep ki jagah low-resolution test kiya.')

# ================================================================ TAB 1
with tabs[1]:
    if not MODELS_OK:
        st.info('Weights chahiye. README mein dekhein.')
    else:
        GT = None
        try: GT = load_test_set()
        except Exception: pass
        c1, c2 = st.columns([1, 2.2])
        with c1:
            src = st.radio('Image source', ['Upload', 'Sample from test set'], horizontal=True)
            up = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png']) if src == 'Upload' else None
            idx = st.slider('Sample number', 0, len(GT) - 1, 0, key='ls') if (src != 'Upload' and GT) else 0
            mc = st.radio('Model', ['Both', 'YOLOv1', 'YOLO11n'], horizontal=True)
            conf = st.slider('Confidence threshold', 0.01, 0.95, DEF_CONF, 0.01)
            imgsz = st.selectbox('YOLO11n input size (px)', SIZES, index=SIZES.index(BEST_SIZE))
            eff = st.slider('Low-resolution test (448 = off)', 128, 448, 448, 32)
            st.caption('Tip: threshold kam karo to zyada boxes (false alarms), zyada karo to kuch log miss.')
        with c2:
            im = Image.open(up).convert('RGB') if up else (Image.open(GT[idx]['path']).convert('RGB') if GT and src != 'Upload' else None)
            if im is None: st.info('Image upload karein ya sample chunein.')
            else:
                cols = st.columns(2); gtb = GT[idx]['boxes'] if (GT and src != 'Upload') else None
                base = im
                if gtb is not None: base, _ = draw(im, gtb, np.ones(len(gtb)), 0, CG, 2)
                if mc in ('Both', 'YOLOv1'):
                    b, s, ms = run_v1(im, conf, eff); o, n = draw(base, b, s, conf, C1)
                    cols[0].image(o, caption=f'YOLOv1 (red): {n} pedestrian(s), {ms:.0f} ms, fixed 448px')
                if mc in ('Both', 'YOLO11n'):
                    b, s, ms = run_y(im, conf, imgsz, eff); o, n = draw(base, b, s, conf, C2)
                    cols[1].image(o, caption=f'YOLO11n (blue): {n} pedestrian(s), {ms:.0f} ms, {imgsz}px')
                if gtb is not None: st.caption(f'Green = ground truth ({len(gtb)} pedestrian(s))')

# ================================================================ TAB 2
with tabs[2]:
    if not MODELS_OK: st.info('Weights chahiye.')
    else:
        try: GT = load_test_set()
        except Exception as e: GT = None; st.error(f'Test images load nahi huin: {e}')
        if GT:
            a, b_, c_ = st.columns(3)
            i = a.slider('Test image number', 0, len(GT) - 1, 0)
            c = b_.slider('Confidence threshold', 0.01, 0.95, DEF_CONF, 0.01, key='tc')
            sz = c_.selectbox('YOLO11n input size', SIZES, index=SIZES.index(BEST_SIZE), key='tz')
            g = GT[i]; im = Image.open(g['path']).convert('RGB'); cols = st.columns(2); ns = []
            for col, nm, cl, res in [(cols[0], 'YOLOv1', C1, run_v1(im, c)), (cols[1], 'YOLO11n', C2, run_y(im, c, sz))]:
                o, _ = draw(im, g['boxes'], np.ones(len(g['boxes'])), 0, CG, 2); o, n = draw(o, res[0], res[1], c, cl)
                ns.append(n); col.image(o, caption=nm)
            st.write(f"**{g['name']}**: ground truth {len(g['boxes'])}, YOLOv1 {ns[0]}, YOLO11n {ns[1]} (green = ground truth)")
            st.divider(); st.markdown('##### Poore test set par is threshold ka asar')
            if st.button('Evaluate all test images at this threshold'):
                rows = []
                for nm, fn in [('YOLOv1', lambda im: run_v1(im, c)), ('YOLO11n', lambda im: run_y(im, c, sz))]:
                    tp = fp = fn_ = 0
                    for gg in GT:
                        b, s, _ = fn(Image.open(gg['path']).convert('RGB')); x, y, z = match(gg['boxes'], b, s, c)
                        tp += x; fp += y; fn_ += z
                    p = tp / max(tp + fp, 1); r = tp / max(tp + fn_, 1)
                    rows.append(dict(model=nm, TP=tp, FP=fp, FN=fn_, precision=p, recall=r, f1=2*p*r/max(p+r, 1e-9)))
                d = pd.DataFrame(rows); st.dataframe(d.round(3), use_container_width=True)
                st.plotly_chart(style(px.bar(d.melt('model', ['precision', 'recall', 'f1']), x='variable', y='value',
                    color='model', barmode='group', color_discrete_map=COL, title='Precision / Recall / F1 (IoU 0.5)'), 330),
                    use_container_width=True)

# ================================================================ TAB 3
with tabs[3]:
    exp = st.radio('Experiment chunein', ['1) Confidence threshold', '2) Input size', '3) Low-resolution robustness'],
                   horizontal=True)
    if exp.startswith('1'):
        ms_ = st.multiselect('Models', ['YOLOv1', 'YOLO11n'], ['YOLOv1', 'YOLO11n'])
        d = dc[dc.model.isin(ms_)]
        cc = st.columns(3)
        for col, m_ in zip(cc, ['precision', 'recall', 'f1']):
            f = px.line(d, x='conf', y=m_, color='model', markers=True, color_discrete_map=COL, title=m_.capitalize())
            f.update_yaxes(range=[0, 1.02]); col.plotly_chart(style(f, 330), use_container_width=True)
        t_ = st.select_slider('Threshold chunein', options=sorted(dc.conf.unique()), value=0.25)
        r_ = dc[np.isclose(dc.conf, t_)].set_index('model')[['precision', 'recall', 'f1', 'n_det']]
        st.dataframe(r_.round(3), use_container_width=True)
        pr = px.line(d.sort_values('recall'), x='recall', y='precision', color='model', markers=True,
                     color_discrete_map=COL, hover_data=['conf'], title='Precision-Recall trade-off')
        st.plotly_chart(style(pr, 360), use_container_width=True)
        st.success(f'Nateeja: YOLOv1 best F1 {f1v:.2f} @ {BEST_CONF["YOLOv1"]:g}; YOLO11n best F1 {f1y:.2f} @ {BEST_CONF["YOLO11n"]:g}.')
    elif exp.startswith('2'):
        a, b = st.columns(2)
        f = go.Figure()
        f.add_scatter(x=ds.imgsz, y=ds.map50, name='mAP@0.5', mode='lines+markers', line_color=C2)
        f.add_scatter(x=ds.imgsz, y=ds.map5095, name='mAP@0.5:0.95', mode='lines+markers', line_color='#ffa94d')
        f.update_layout(title='Accuracy vs input size', xaxis_title='px', yaxis=dict(range=[0.7, 1.02]))
        a.plotly_chart(style(f), use_container_width=True)
        fb = px.bar(ds, x='imgsz', y='ms_per_image', text=ds.fps.round(1).astype(str) + ' FPS', title='Inference time vs size')
        fb.update_traces(marker_color='#ffa94d'); fb.update_xaxes(type='category')
        b.plotly_chart(style(fb), use_container_width=True)
        hm = T['grid'].pivot(index='imgsz', columns='conf', values='f1')
        fh = px.imshow(hm, text_auto='.2f', color_continuous_scale='Viridis', aspect='auto',
                       labels=dict(x='confidence', y='input size', color='F1'), title='YOLO11n: F1 over size × confidence')
        st.plotly_chart(style(fh, 360), use_container_width=True)
        v1_ms = float(T['test'][T['test'].model == 'YOLOv1'].ms_per_image.iloc[0])
        sc = px.scatter(ds, x='ms_per_image', y='map5095', text='imgsz', title='Accuracy vs speed (val)')
        sc.update_traces(marker=dict(size=14, color=C2), textposition='top center', name='YOLO11n')
        sc.add_scatter(x=[v1_ms], y=[float(T['test'][T['test'].model == 'YOLOv1'].map5095.iloc[0])], mode='markers+text',
                       text=['YOLOv1 (test)'], marker=dict(size=18, symbol='star', color=C1), name='YOLOv1')
        st.plotly_chart(style(sc, 380), use_container_width=True)
        st.dataframe(ds.round(3), use_container_width=True)
        st.success(f'Nateeja: size bara karne se mAP@0.5 nahi barhta, time barhta hai. Best balance {BEST_SIZE}px.')
    else:
        a, b = st.columns(2)
        for col, m_, ttl in [(a, 'map50', 'mAP@0.5'), (b, 'map5095', 'mAP@0.5:0.95')]:
            f = px.line(dr, x='eff_res', y=m_, color='model', markers=True, color_discrete_map=COL,
                        title=f'Robustness: {ttl}', labels=dict(eff_res='effective resolution (px, phir 448 tak upscale)'))
            f.update_yaxes(range=[0, 1.02]); col.plotly_chart(style(f), use_container_width=True)
        st.dataframe(dr.round(3), use_container_width=True)
        st.success(f'Nateeja: YOLO11n {r_at("YOLO11n", 448):.2f} → {r_at("YOLO11n", lo_e):.2f}; '
                   f'YOLOv1 {r_at("YOLOv1", 448):.2f} → {r_at("YOLOv1", lo_e):.2f} (mAP@0.5).')

# ================================================================ TAB 4
with tabs[4]:
    st.markdown('##### Final test results (settings val par chuni gayi, test sirf ek dafa score hua)')
    st.dataframe(ft.round(3), use_container_width=True)
    f = px.bar(ft.assign(run=ft.model + ' · ' + ft.setting).melt('run', ['map50', 'map5095', 'f1']),
               x='run', y='value', color='variable', barmode='group', title='Final test metrics')
    st.plotly_chart(style(f, 380), use_container_width=True)
    st.markdown('##### Team results: augmentation ablation (3 seeds, mean ± std)')
    st.dataframe(tm, use_container_width=True)
    rows = []
    for r in tm.itertuples():
        for key, nm in [('test_map50', 'Test mAP@0.5'), ('test_map5095', 'Test mAP@0.5:0.95'), ('test_recall', 'Test recall')]:
            m_, s_ = pm(getattr(r, key)); rows.append(dict(model=r.model, variant=r.variant, metric=nm, mean=m_, std=s_))
    d = pd.DataFrame(rows); cols = st.columns(3)
    for col, nm in zip(cols, d.metric.unique()):
        x = d[d.metric == nm]
        f = px.bar(x, x='model', y='mean', error_y='std', color='variant', barmode='group', title=nm,
                   color_discrete_map={'no_aug': '#ff6b6b', 'default_aug': '#51cf66'})
        col.plotly_chart(style(f, 340), use_container_width=True)
    st.caption('Error bar = std over 3 seeds. YOLOv1 ke bars bohat lambe, yani result unstable.')

# ================================================================ TAB 5
with tabs[5]:
    qa = {
        'Confidence threshold kya hota hai?': 'Model har box ke saath 0 se 1 ka yakeen deta hai. Threshold se kam wale boxes hata diye jate hain. '
            'Kam threshold = zyada detections lekin zyada galat; zyada threshold = sirf pakke boxes lekin kuch log miss.',
        'Precision, Recall, F1?': 'Precision = jitne boxes diye un mein sahi kitne. Recall = asli logon mein se kitne pakde. F1 = dono ka balance.',
        'mAP@0.5 aur mAP@0.5:0.95?': 'mAP@0.5 aasaan test (50% overlap). mAP@0.5:0.95 sakht test, box tight hona chahiye, IoU 0.5 se 0.95 ka average.',
        'YOLOv1 sirf 448px kyun leta hai?': 'Us ka head 7x7 fully-connected layer hai jo fixed feature size expect karta hai. Is liye size sweep ki jagah low-resolution test kiya.',
        'Test set par settings kyun tune nahi ki?': 'Validation par settings chuni, test sirf ek dafa. Warna test par tuning "cheating" (data leakage) hoti.',
        'Augmentation ka kya asar raha?': f'YOLO11n mAP@0.5:0.95 mein {aug_gain:+.3f}; YOLOv1 mein {aug_gain1:+.3f} aur variance bara.',
        '320px, 384px se slow kyun?': 'Timing CPU par li gayi, is liye noise hai. Bara trend yehi hai ke 640px sab se slow.',
        'Is project ki limitations?': 'Sirf 26 test images, ablations 1 seed, YOLOv1 sirf 448px. Zyada data aur seeds se conclusions mazboot honge.'}
    for q, a in qa.items():
        with st.expander(q): st.write(a)
