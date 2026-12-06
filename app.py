"""Interactive CWRU bearing-vibration anomaly exploration dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.data_loader import load_dataset
from src.feature_extraction import recording_features, extract_features, make_windows, FEATURE_NAMES
from src.anomaly_detection import train_model, score_features
from src.evaluation import evaluate, threshold_baseline


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "cwru"
SAMPLE_RATE = 12000
WINDOW_SIZE = 2048
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#b7ef74", "#e6a36f", "#78bdd1", "#d87979"]

st.set_page_config(page_title="Bearing Monitor", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    :root { --ink: #edf2ef; --muted: #98a59e; --line: #283531; --paper: #0b100f; --accent: #b7ef74; --green: #b7ef74; --navy: #101816; --panel: #121a17; }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1440px; padding: 2.4rem 3.2rem 4.5rem; }

    /* Sidebar: dark, quiet navigation with one clear active state. */
    [data-testid="stSidebar"] { background: #0e1513; border-right: 1px solid #26312d; }
    [data-testid="stSidebar"] > div:first-child { background: var(--navy); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #aebbb4 !important; }
    [data-testid="stSidebar"] .eyebrow { color: #a7b8ae; margin: .2rem 0 .75rem; }
    .sidebar-brand { padding: .6rem 0 1.45rem; border-bottom: 1px solid #3b4843; margin-bottom: 1.4rem; }
    .brand-mark { display: inline-flex; width: 33px; height: 33px; align-items: center; justify-content: center; border: 1px solid #67776d; border-radius: 7px; color: var(--accent); font-size: .72rem; font-weight: 700; letter-spacing: .04em; margin-bottom: .8rem; }
    .brand-name { color: #f2f6f3; font-size: 1rem; font-weight: 650; letter-spacing: .01em; }
    .brand-sub { color: #9eada4; font-size: .72rem; margin-top: .22rem; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: .28rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label { padding: .62rem .72rem; border: 1px solid transparent; border-radius: 6px; transition: background .15s ease; }
    [data-testid="stSidebar"] [role="radiogroup"] label p { color: #c1cbc5 !important; font-size: .91rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #2c3935; }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #26362f; border-color: #47604e; box-shadow: inset 2px 0 0 var(--accent); }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff !important; font-weight: 600; }
    [data-testid="stSidebar"] [role="radiogroup"] label span[data-testid="stMarkdownContainer"] { margin-left: .15rem; }
    [data-testid="stSidebar"] hr { border-color: #3b4843; margin: 1.3rem 0; }
    .sidebar-note { border: 1px solid #35443d; background: #18221e; border-radius: 6px; padding: .8rem .85rem; color: #c1cbc5; font-size: .78rem; line-height: 1.5; }
    .sidebar-note span { color: var(--accent); font-size: .68rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; display: block; margin-bottom: .3rem; }

    h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
    h1 { font-size: 2.25rem !important; font-weight: 650 !important; margin-bottom: .25rem !important; }
    h2 { font-size: 1.45rem !important; font-weight: 620 !important; margin-top: 1.8rem !important; }
    h3 { font-size: 1.05rem !important; font-weight: 620 !important; }
    p, li { color: #c3ccc7; line-height: 1.65; }
    .eyebrow { color: var(--green); font-size: .69rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; margin-bottom: .5rem; }
    .lede { color: #adb9b2; font-size: 1.02rem; max-width: 740px; line-height: 1.7; }
    .overview-card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 1.2rem 1.35rem; box-shadow: 0 8px 28px rgba(0,0,0,.12); }
    .overview-card .row { display: flex; justify-content: space-between; gap: 1rem; padding: .62rem 0; border-bottom: 1px solid #26312d; color: #a5b1aa; font-size: .86rem; }
    .overview-card .row:last-child { border-bottom: 0; }
    .overview-card strong { color: var(--ink); font-weight: 600; text-align: right; }

    [data-testid="stMetric"] { background: var(--panel); padding: 1rem 1.2rem; border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 8px 28px rgba(0,0,0,.12); }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.7rem; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--panel); }
    [data-testid="stAlert"] { border-radius: 7px; border: 1px solid var(--line); }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div { background: #17211d; border-color: #35443d; border-radius: 6px; }
    [data-testid="stSelectbox"] label, [data-testid="stSlider"] label { color: #adb9b2; font-size: .84rem; }
    [data-testid="stPlotlyChart"] { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: .35rem; box-shadow: 0 8px 28px rgba(0,0,0,.12); }
    [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stAlert"] { background: #17211d; color: var(--ink); }
    .spline-card { height: 500px; width: 100%; position: relative; overflow: hidden; border: 1px solid #283531; border-radius: 16px; background: radial-gradient(ellipse at 75% 50%, #202d28 0%, #0d1311 44%, #080c0b 100%); box-shadow: 0 28px 80px rgba(0,0,0,.35); color: #f7faf8; isolation: isolate; }
    .spline-card:before { content: ''; position: absolute; inset: 0; z-index: 1; pointer-events: none; opacity: .12; background-image: linear-gradient(rgba(255,255,255,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.08) 1px, transparent 1px); background-size: 42px 42px; mask-image: linear-gradient(90deg, #000, transparent 85%); }
    .spline-spotlight { position: absolute; inset: 0; z-index: 2; pointer-events: none; background: radial-gradient(420px circle at var(--spot-x, 72%) var(--spot-y, 42%), rgba(183,239,116,.16), transparent 72%); transition: background .12s ease; }
    .spline-copy { position: absolute; z-index: 3; left: 6%; top: 50%; transform: translateY(-50%); width: 43%; }
    .spline-kicker { color: #c3ef91; letter-spacing: .16em; font-size: .68rem; text-transform: uppercase; font-weight: 700; }
    .spline-title { color: #f6f8f6; font-size: clamp(2.3rem, 4vw, 3.8rem); line-height: 1.02; letter-spacing: -.055em; font-weight: 680; margin: 1rem 0; }
    .spline-description { color: #b7c1bb; font-size: 1rem; line-height: 1.65; max-width: 440px; }
    .spline-meta { display: flex; gap: 1.2rem; flex-wrap: wrap; margin-top: 2rem; color: #c2cdc6; font-size: .74rem; letter-spacing: .04em; }
    .spline-meta b { color: #f4f8f5; font-weight: 600; }
    .spline-view { position: absolute; right: 0; top: 0; width: 58%; height: 100%; z-index: 0; }
    .spline-view spline-viewer { width: 100%; height: 100%; display: block; }
    @media (max-width: 760px) { .spline-card { height: 610px; } .spline-copy { top: 2rem; left: 7%; transform: none; width: 86%; } .spline-view { top: 45%; width: 100%; height: 55%; } .spline-meta { margin-top: 1rem; } }
    @media (max-width: 900px) { [data-testid="stMainBlockContainer"] { padding: 1.4rem 1.2rem 3rem; } }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('''<div class="sidebar-brand">
        <div class="brand-mark">BM</div>
        <div class="brand-name">Bearing Monitor</div>
        <div class="brand-sub">Vibration study · CWRU</div>
    </div>''', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    page = st.radio("", ["Overview", "Recordings", "Signal", "Window review", "Evaluation", "Feature guide"], label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="sidebar-note"><span>Prototype</span>For learning and signal review. An alert means unusual relative to the reference recording; it is not a confirmed fault diagnosis.</div>', unsafe_allow_html=True)

if page != "Overview":
    st.markdown('<div class="eyebrow">CWRU · 12 kHz drive-end data</div>', unsafe_allow_html=True)
    st.title(page)

@st.cache_data(show_spinner="Reading MATLAB recordings…")
def get_records():
    return load_dataset(DATA_DIR)

try:
    records = get_records()
except (FileNotFoundError, ValueError, OSError) as exc:
    records = []
    st.warning(f"Dataset setup needed: {exc}")
    st.markdown("Download the five files listed in [data/README.md](data/README.md) into `data/raw/cwru/`, then refresh this page.")

if page == "Overview":
    hero_html = r'''<!doctype html><html><head>
      <meta name="viewport" content="width=device-width,initial-scale=1" />
      <script type="module" src="https://unpkg.com/@splinetool/viewer@2.0.75/build/spline-viewer.js"></script>
      <style>
        * { box-sizing: border-box; }
        html, body { margin: 0; width: 100%; height: 100%; background: transparent; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        .spline-card { height: 500px; width: 100%; position: relative; overflow: hidden; border: 1px solid #283531; border-radius: 16px; background: radial-gradient(ellipse at 76% 48%, #263a31 0%, #101714 43%, #080c0b 100%); box-shadow: 0 28px 80px rgba(0,0,0,.38); color: #f7faf8; isolation: isolate; }
        .spline-card:before { content: ''; position: absolute; inset: 0; z-index: 1; pointer-events: none; opacity: .12; background-image: linear-gradient(rgba(255,255,255,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.08) 1px, transparent 1px); background-size: 42px 42px; mask-image: linear-gradient(90deg, #000, transparent 85%); }
        .spline-spotlight { position: absolute; inset: 0; z-index: 2; pointer-events: none; background: radial-gradient(420px circle at var(--spot-x, 72%) var(--spot-y, 42%), rgba(183,239,116,.17), transparent 72%); }
        .spline-copy { position: absolute; z-index: 3; left: 6%; top: 50%; transform: translateY(-50%); width: 43%; }
        .kicker { color: #c3ef91; letter-spacing: .16em; font-size: 10px; text-transform: uppercase; font-weight: 700; }
        h1 { color: #f6f8f6; font-size: clamp(36px, 4vw, 58px); line-height: 1.02; letter-spacing: -.055em; font-weight: 680; margin: 18px 0; }
        .description { color: #b7c1bb; font-size: 15px; line-height: 1.7; max-width: 400px; }
        .meta { display: flex; gap: 20px; flex-wrap: wrap; margin-top: 28px; color: #c2cdc6; font-size: 11px; letter-spacing: .04em; }
        .meta b { color: #f4f8f5; font-weight: 600; }
        .scene { position: absolute; right: 0; top: 0; width: 58%; height: 100%; z-index: 0; }
        spline-viewer { width: 100%; height: 100%; display: block; }
        @media (max-width: 680px) { .spline-card { height: 590px; } .spline-copy { top: 28px; left: 7%; transform: none; width: 86%; } .scene { top: 42%; width: 100%; height: 58%; } .meta { margin-top: 17px; gap: 12px; } }
      </style></head><body>
      <div class="spline-card" id="hero">
        <div class="scene"><spline-viewer url="https://prod.spline.design/kZDDjO5HuC9GJUM2/scene.splinecode" events-target="global" loading-anim></spline-viewer></div>
        <div class="spline-spotlight"></div>
        <div class="spline-copy">
          <div class="kicker">Condition monitoring · CWRU bearing study</div>
          <h1>Read the signal.<br>Spot the change.</h1>
          <div class="description">Explore bearing vibration recordings and review the windows that differ from a healthy reference.</div>
          <div class="meta"><span>CHANNEL&nbsp; <b>Drive end</b></span><span>RATE&nbsp; <b>12 kHz</b></span><span>WINDOW&nbsp; <b>0.171 s</b></span></div>
        </div>
      </div>
      <script>
        const hero = document.getElementById('hero');
        hero.addEventListener('pointermove', (event) => {
          const rect = hero.getBoundingClientRect();
          hero.style.setProperty('--spot-x', `${event.clientX - rect.left}px`);
          hero.style.setProperty('--spot-y', `${event.clientY - rect.top}px`);
        });
      </script></body></html>'''
    components.html(hero_html, height=520, scrolling=False)
    st.markdown("### How this prototype works")
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.write("A bearing’s vibration changes with its condition. This project divides the drive-end accelerometer recording into short windows, calculates a few readable signal features, then checks whether each window resembles the healthy reference recording.")
        st.markdown("**Workflow**  \nLoad recordings → inspect the signal → calculate features → fit on healthy data → review held-out results")
    with right:
        st.markdown('''<div class="overview-card">
            <div class="row"><span>Data source</span><strong>CWRU Bearing Data Center</strong></div>
            <div class="row"><span>Sensor channel</span><strong>Drive-end accelerometer</strong></div>
            <div class="row"><span>Sampling rate</span><strong>12,000 samples / second</strong></div>
            <div class="row"><span>Reference recording</span><strong>97 · healthy · 0 HP</strong></div>
        </div>''', unsafe_allow_html=True)
    st.markdown("### Evaluation setup")
    st.write("The model fits on healthy recording 97. Recordings 98, 105, 118, and 130 are held out by recording, so windows from the same recording are not split across training and evaluation.")
    st.caption("The 3D scene is decorative. Model results come from the downloaded CWRU recordings. Seeded test-rig faults do not establish performance on other machines or operating conditions.")

elif page == "Recordings":
    st.header("Recordings")
    if records:
        meta = pd.DataFrame([r["metadata"] for r in records])
        a, b, c = st.columns(3)
        a.metric("Recordings loaded", len(records))
        a.metric("Total drive-end samples", f"{sum(len(r['signal']) for r in records):,}")
        a.metric("Sample rate", "12,000 Hz")
        st.write("Each `.mat` file is one experimental recording. Channels are accelerometer measurements; `DE` means drive end, `FE` fan end, `BA` base, and `RPM` motor speed. This prototype analyzes the DE channel.")
        st.dataframe(meta[["recording_id", "description", "label", "load_hp", "fault", "channel"]], use_container_width=True, hide_index=True)
        stats = pd.DataFrame([{"recording_id": r["metadata"]["recording_id"], "samples": len(r["signal"]), "mean": np.mean(r["signal"]), "std": np.std(r["signal"]), "min": np.min(r["signal"]), "max": np.max(r["signal"])} for r in records])
        st.subheader("Signal summary")
        st.dataframe(stats, use_container_width=True, hide_index=True)
    else:
        st.write("The source contains normal baseline recordings at four loads and fault recordings for inner race, ball, and outer race defects. The selected subset is described in `data/README.md`.")

elif page == "Signal":
    st.header("Signal")
    if records:
        records_by_id = {r["metadata"]["recording_id"]: r for r in records}
        selected_id = st.selectbox("Recording", list(records_by_id), format_func=lambda record_id: f"{record_id} — {records_by_id[record_id]['metadata']['description']}")
        selected = records_by_id[selected_id]
        x = selected["signal"]
        seconds = min(1.0, len(x) / SAMPLE_RATE)
        view_count = min(len(x), int(seconds * SAMPLE_RATE))
        time = np.arange(view_count) / SAMPLE_RATE
        frame = pd.DataFrame({"time (s)": time, "acceleration (dataset units)": x[:view_count]})
        st.plotly_chart(px.line(frame, x="time (s)", y="acceleration (dataset units)", title="First second of drive-end vibration"), use_container_width=True)
        col1, col2 = st.columns(2)
        col1.plotly_chart(px.histogram(x=x[:view_count], nbins=60, title="Amplitude distribution"), use_container_width=True)
        centered = x[:view_count] - np.mean(x[:view_count])
        spectrum = np.abs(np.fft.rfft(centered))
        frequency = np.fft.rfftfreq(view_count, d=1 / SAMPLE_RATE)
        col2.plotly_chart(px.line(x=frequency[1:], y=spectrum[1:], labels={"x": "Frequency (Hz)", "y": "Magnitude"}, title="FFT frequency spectrum"), use_container_width=True)
        st.caption("The FFT reorganizes the signal into frequency components. Peaks indicate strong repeating vibration frequencies; a peak by itself does not identify a specific defect.")
    else:
        st.info("Add dataset files to enable signal plots.")

elif page == "Window review":
    st.header("Window review")
    if records:
        frames = [recording_features(r["signal"], r["metadata"], WINDOW_SIZE) for r in records]
        all_features = pd.concat(frames, ignore_index=True)
        training = all_features[all_features.recording_id == "97"]
        if training.empty:
            st.error("Training file 97.mat is required. See data/README.md.")
        else:
            model = train_model(training)
            records_by_id = {r["metadata"]["recording_id"]: r for r in records}
            options = [record_id for record_id in records_by_id if record_id != "97"] or list(records_by_id)
            selected_id = st.selectbox("Recording to score", options, format_func=lambda record_id: f"{record_id} — {records_by_id[record_id]['metadata']['description']}")
            selected = records_by_id[selected_id]
            subset = all_features[all_features.recording_id == selected_id]
            scored = score_features(model, subset)
            anomalies = int(scored.is_anomaly.sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Windows", len(scored))
            c2.metric("Flagged windows", anomalies)
            c3.metric("Flagged share", f"{anomalies / max(len(scored), 1):.1%}")
            st.write("A larger anomaly score means the window is more unusual relative to the healthy training distribution. The threshold is learned by Isolation Forest using a 5% training contamination setting; it is a tuning choice, not a measured real-world fault rate.")
            chart = px.scatter(scored, x="start_seconds", y="anomaly_score", color="is_anomaly", color_discrete_map={True: "#d62728", False: "#2878b5"}, title="Window anomaly scores (red = flagged)")
            st.plotly_chart(chart, use_container_width=True)
            st.subheader("Most unusual windows")
            st.dataframe(scored.sort_values("anomaly_score", ascending=False)[["window", "start_seconds", "end_seconds", "anomaly_score", *FEATURE_NAMES]].head(10), use_container_width=True, hide_index=True)
            typical = training[FEATURE_NAMES].median()
            chosen = scored.sort_values("anomaly_score", ascending=False).iloc[0]
            deltas = pd.DataFrame({"feature": FEATURE_NAMES, "selected window": [chosen[name] for name in FEATURE_NAMES], "training median": [typical[name] for name in FEATURE_NAMES]})
            st.subheader("Feature context for the most unusual window")
            st.dataframe(deltas, hide_index=True, use_container_width=True)
            st.caption("This comparison shows differences from healthy training medians. Isolation Forest does not provide causal explanations or diagnose which bearing part is damaged.")
    else:
        st.info("Add dataset files to enable anomaly detection.")

elif page == "Evaluation":
    st.header("Evaluation")
    if records:
        frames = [recording_features(r["signal"], r["metadata"], WINDOW_SIZE) for r in records]
        features = pd.concat(frames, ignore_index=True)
        train = features[features.recording_id == "97"]
        test = features[features.recording_id != "97"]
        if train.empty or test.empty or not (test.label == "fault").any():
            st.info("Evaluation needs 97.mat as training and held-out healthy plus fault recordings. See data/README.md.")
        else:
            scored = score_features(train_model(train), test)
            result = evaluate(scored)
            baseline_scored, rms_cutoff = threshold_baseline(train, test)
            baseline_result = evaluate(baseline_scored.rename(columns={"baseline_anomaly": "is_anomaly"}))
            st.subheader("Isolation Forest and a simple RMS baseline")
            st.write(f"The baseline flags windows whose RMS exceeds the 99th percentile of training RMS (cutoff: {rms_cutoff:.4g}). It is intentionally simple and can miss faults that do not raise overall signal magnitude.")
            st.dataframe(pd.DataFrame([
                {"model": "Isolation Forest", "precision": result["precision"], "recall": result["recall"], "F1": result["f1"]},
                {"model": "RMS threshold", "precision": baseline_result["precision"], "recall": baseline_result["recall"], "F1": baseline_result["f1"]},
            ]), hide_index=True, use_container_width=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{result['precision']:.3f}")
            c2.metric("Recall", f"{result['recall']:.3f}")
            c3.metric("F1", f"{result['f1']:.3f}")
            cm = result["confusion_matrix"]
            fig = px.imshow(cm, text_auto=True, x=["Predicted normal", "Predicted fault"], y=["Actual normal", "Actual fault"], color_continuous_scale="Blues", title="Held-out window confusion matrix")
            st.plotly_chart(fig, use_container_width=True)
            st.write("**False positive:** a healthy held-out window flagged as unusual. **False negative:** a fault-labelled window that the model did not flag. Precision answers how often flagged windows are faults; recall answers how much of the fault-labelled data was flagged; F1 balances both.")
            st.warning("Windows are the metric unit, but the independent test units are recordings. Neighboring windows are correlated, so these scores are an educational descriptive evaluation, not a broad statistical guarantee. The one held-out healthy load also differs from training load.")
    else:
        st.info("Add dataset files to calculate metrics; performance is never hardcoded.")

elif page == "Feature guide":
    st.header("Feature guide")
    meanings = {
        "mean": "Average signed acceleration; often near zero after sensor centering.",
        "std": "Spread around the mean; larger values mean more varying vibration.",
        "rms": "Typical signal magnitude, related to vibration energy.",
        "minimum / maximum": "Lowest and highest sample in the window.",
        "peak_to_peak": "Maximum minus minimum; a simple vibration range.",
        "energy": "Sum of squared samples; depends on both signal size and window length.",
        "skewness": "Whether the amplitude distribution leans toward one side.",
        "kurtosis": "How heavy-tailed or peak/spike-prone the distribution is versus a Gaussian reference.",
        "dominant frequency": "Frequency with the strongest nonzero FFT magnitude.",
        "spectral centroid": "Magnitude-weighted average frequency, a rough measure of where spectral energy sits.",
    }
    for term, meaning in meanings.items():
        st.markdown(f"**{term.title()}** — {meaning}")
    st.subheader("Why Isolation Forest?")
    st.write("It is an unsupervised method: it does not need fault labels to fit. It repeatedly splits feature values at random. Unusual points tend to be isolated in fewer splits than ordinary points. Here, only healthy training windows are fitted, then the model scores later recordings.")
    st.subheader("Limits and interpretation")
    st.write("An anomaly means ‘different from the training examples under these features.’ Load changes can also look unusual. Seeded CWRU defects on one test rig do not represent every real bearing or robot. Isolation Forest cannot name the cause. A production system would need representative machines, operating conditions, sensor calibration, carefully chosen thresholds, expert review, and safety validation.")
