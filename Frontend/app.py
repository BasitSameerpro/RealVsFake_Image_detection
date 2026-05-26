import time
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="NEURAL FORENSICS LAB",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

import importlib
import core.model_registry
import core.inference
import core.explainability
import ui.styles
import ui.components

# Force reload submodules to prevent Streamlit from caching stale file lists or inference functions
importlib.reload(core.model_registry)
importlib.reload(core.inference)
importlib.reload(core.explainability)
importlib.reload(ui.styles)
importlib.reload(ui.components)

from ui.styles import inject_css
from ui.components import (
    section_title, show_image, show_image_with_scanner,
    verdict_badge, confidence_meter, telemetry_row,
    model_selector, xai_mode_selector, status_line,
)
from core.model_registry import MODEL_REGISTRY, get_model_meta
from core.inference import run_inference
from core.explainability import generate_gradcam_overlay, shap_explanation_classical

inject_css()

# ── Session state init ────────────────────────────────────────────────────────
for key, default in [("run_clicked", False), ("prev_file", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:1.2rem 0; border-bottom:1px solid rgba(255,255,255,0.06); margin-bottom:1.5rem; display:flex; justify-content:space-between; align-items:flex-end;">
    <div>
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#8E95A5; letter-spacing:0.25em;">NEURAL IMAGE FORENSICS LAB v1.2</span>
        <h1 style="margin:0.3rem 0 0 0; font-size:2.1rem; font-weight:500; letter-spacing:-0.03em; color:#FFF;">NEURAL LENS DETECTOR</h1>
        <p style="margin:0.4rem 0 0 0; font-size:0.82rem; color:#8E95A5; line-height:1.4; font-family:'Inter',sans-serif;">
            Multi-model forensic detection system combining classical feature engineering with deep CNN architectures
        </p>
    </div>
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:var(--color-authentic); letter-spacing:0.1em; display:flex; align-items:center; padding-bottom:0.5rem;">
        <span style="width:6px; height:6px; background:var(--color-authentic); border-radius:50%; display:inline-block; margin-right:8px; box-shadow:0 0 8px var(--color-authentic);"></span>
        SYSTEM ONLINE
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="margin-bottom:1.5rem;"><span style="font-family:\'JetBrains Mono\',monospace; font-size:0.65rem; color:var(--text-muted); letter-spacing:0.2em;">CONTROL INTERFACE</span></div>', unsafe_allow_html=True)

    selected_model_key = model_selector(MODEL_REGISTRY)
    model_meta = get_model_meta(selected_model_key)

    st.markdown("<hr>", unsafe_allow_html=True)

    xai_options = [model_meta["xai_method"]] if model_meta["xai_method"] else ["SHAP"]
    xai_mode = xai_mode_selector(xai_options)

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown('<label style="font-family:\'JetBrains Mono\',monospace; font-size:0.7rem; color:var(--text-muted); letter-spacing:0.05em; font-weight:700; display:block; margin-bottom:6px;">PATCH AGGREGATION</label>', unsafe_allow_html=True)
    agg_strategy = st.selectbox(
        "",
        options=["Top-3 Average", "Average (Global)", "Top-10% Average", "Top-20% Average", "Max (Local)"],
        index=0,
        key="agg_strategy_selector",
        label_visibility="collapsed"
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown('<label style="font-family:\'JetBrains Mono\',monospace; font-size:0.7rem; color:var(--text-muted); letter-spacing:0.05em; font-weight:700; display:block; margin-bottom:6px;">DETECTION THRESHOLD</label>', unsafe_allow_html=True)
    threshold = st.slider("", min_value=0.50, max_value=0.99, value=0.70, step=0.01, format="%.2f", label_visibility="collapsed")
    st.markdown(f'<p style="font-family:\'JetBrains Mono\',monospace; font-size:0.65rem; color:var(--text-muted); margin-top:-0.4rem;">Flag AI when P(AI) ≥ {threshold:.2f}</p>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="glass-panel" style="margin-top:2rem; padding:1rem;">
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:var(--text-muted); display:block; margin-bottom:0.8rem; letter-spacing:0.05em;">CORE SPECS</span>
        <div style="display:flex; justify-content:space-between; margin-bottom:0.4rem; border-bottom:1px solid rgba(255,255,255,0.03); padding-bottom:0.3rem;">
            <span style="font-size:0.72rem; color:var(--text-muted);">Architecture</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#FFF; font-weight:700;">{model_meta['type']}</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-bottom:0.4rem; border-bottom:1px solid rgba(255,255,255,0.03); padding-bottom:0.3rem;">
            <span style="font-size:0.72rem; color:var(--text-muted);">Parameters</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#FFF; font-weight:700;">{model_meta['params']}</span>
        </div>
        <div style="display:flex; justify-content:space-between;">
            <span style="font-size:0.72rem; color:var(--text-muted);">XAI Method</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#FFF; font-weight:700;">{model_meta['xai_method'] or 'N/A'}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Reset state when file changes ─────────────────────────────────────────────
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = "uploader_v1"
if "demo_image" not in st.session_state:
    st.session_state["demo_image"] = None
if "demo_name" not in st.session_state:
    st.session_state["demo_name"] = None

uploaded_file = st.file_uploader(
    "Upload target image", 
    type=["png", "jpg", "jpeg", "webp"], 
    label_visibility="collapsed",
    key=st.session_state["uploader_key"]
)

# Demo selection buttons
st.markdown("""
<div style="margin: 0.5rem 0 0.4rem 0;">
    <span style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:var(--text-muted); letter-spacing:0.05em; font-weight:700;">◈ OR SELECT DEMO TARGET:</span>
</div>
""", unsafe_allow_html=True)

demo_cols = st.columns(4)
demo_files = [
    ("Real Demo 1", "data/test/REAL/MS_COCO_0072.jpg", "REAL_0000.jpg"),
    ("Real Demo 2", "data/test/REAL/MS_COCO_0589.jpg", "REAL_0001.jpg"),
    ("Fake Demo 1", "data/test/FAKE/fake_6444.jpg", "FAKE_0.jpg"),
    ("Fake Demo 2", "data/test/FAKE/ProGAN_0351.jpg", "FAKE_1.jpg"),
]

for idx, (label, path, name) in enumerate(demo_files):
    with demo_cols[idx]:
        if st.button(label, key=f"demo_btn_{idx}", use_container_width=True, type="secondary"):
            st.session_state["demo_image"] = path
            st.session_state["demo_name"] = name
            st.session_state["run_clicked"] = False
            if "last_inference" in st.session_state:
                del st.session_state["last_inference"]
            import random
            st.session_state["uploader_key"] = f"uploader_{random.randint(0, 10000)}"
            st.rerun()

if uploaded_file is not None:
    st.session_state["demo_image"] = None
    st.session_state["demo_name"] = None

# Determine current image source
pil_image = None
image_name = None
if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_name = uploaded_file.name
elif st.session_state.get("demo_image") is not None:
    try:
        import os
        app_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.dirname(app_dir)
        abs_demo_path = os.path.join(root_dir, st.session_state["demo_image"])
        pil_image = Image.open(abs_demo_path).convert("RGB")
        image_name = st.session_state["demo_name"]
    except Exception as e:
        st.error(f"Failed to load demo image: {e}")

if uploaded_file is not None:
    cur_name = uploaded_file.name
elif st.session_state.get("demo_image") is not None:
    cur_name = st.session_state["demo_name"]
else:
    cur_name = None

if st.session_state["prev_file"] != cur_name:
    st.session_state["run_clicked"] = False
    if "last_inference" in st.session_state:
        del st.session_state["last_inference"]
    st.session_state["prev_file"] = cur_name

# ── Main Grid ─────────────────────────────────────────────────────────────────
col_img, col_result = st.columns([1.1, 1], gap="large")

with col_img:
    section_title("Source Image")
    if pil_image is not None:
        # Use a placeholder so we can swap between normal image and scanner
        img_slot = st.empty()

        if st.session_state.get("run_clicked") and "last_inference" in st.session_state:
            # After scan is done → show the image normally
            with img_slot.container():
                show_image(pil_image)
        else:
            # Before scan → show the image normally
            with img_slot.container():
                show_image(pil_image)

        # Image metadata strip
        import os
        if uploaded_file is not None:
            file_bytes = len(uploaded_file.getvalue())
            format_name = uploaded_file.type.split("/")[-1].upper()
        else:
            app_dir = os.path.dirname(os.path.abspath(__file__))
            root_dir = os.path.dirname(app_dir)
            abs_demo_path = os.path.join(root_dir, st.session_state["demo_image"])
            file_bytes = os.path.getsize(abs_demo_path)
            format_name = st.session_state["demo_image"].split(".")[-1].upper()

        size_kb = file_bytes / 1024.0
        if size_kb > 1024:
            size_str = f"{size_kb/1024.0:.2f} MB"
        else:
            size_str = f"{size_kb:.1f} KB"

        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; margin-top:0.5rem; 
                    font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:var(--text-muted); 
                    border-top: 1px dashed rgba(255,255,255,0.06); padding-top:0.4rem;">
            <span>FILE: {image_name}</span>
            <span>RES: {pil_image.size[0]}×{pil_image.size[1]}</span>
            <span>MODE: {pil_image.mode}</span>
            <span>SIZE: {size_str} ({format_name})</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center; padding:6rem 0; border:1px dashed rgba(255,255,255,0.06); border-radius:6px; background:rgba(15,17,24,0.15); margin-top:1.5rem;">
            <p style="font-family:'JetBrains Mono',monospace; font-size:1.8rem; margin:0; color:rgba(255,255,255,0.15);">◈</p>
            <p style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; letter-spacing:0.2em; margin-top:0.8rem; color:var(--text-muted);">AWAITING TARGET</p>
            <p style="font-size:0.75rem; color:rgba(255,255,255,0.25); max-width:250px; margin:0.5rem auto 0; line-height:1.4;">Upload a JPEG/PNG/WebP image or select a demo target to begin.</p>
        </div>
        """, unsafe_allow_html=True)

with col_result:
    section_title("Analysis")
    if pil_image is None:
        st.markdown("""
        <div style="text-align:center; padding:6rem 0; border:1px solid rgba(255,255,255,0.04); border-radius:6px; background:rgba(15,17,24,0.15); margin-top:1.5rem; opacity:0.5;">
            <p style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; letter-spacing:0.2em; color:var(--text-muted);">SYSTEM STANDBY</p>
        </div>
        """, unsafe_allow_html=True)
    elif not st.session_state.get("run_clicked") and "last_inference" not in st.session_state:
        # ── Show button ──
        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        if st.button("◈  RUN FORENSIC SCAN", use_container_width=True, type="primary"):
            # ── SCANNING PHASE ──
            # 1. Swap image to scanner version with green laser
            with img_slot.container():
                show_image_with_scanner(pil_image)

            # 2. Show single-line status updates while processing
            status_slot = st.empty()

            with status_slot.container():
                status_line("Preprocessing image & extracting features...")

            t0 = time.perf_counter()

            # Small delay so user sees the scanner + status
            time.sleep(0.8)

            with status_slot.container():
                status_line(f"Loading {model_meta['display_name']} weights...")

            time.sleep(0.5)

            with status_slot.container():
                status_line("Running inference through classification model...")

            try:
                result = run_inference(selected_model_key, pil_image, agg_strategy)
            except Exception as e:
                st.error(f"Inference error: {e}")
                st.stop()

            inference_ms = (time.perf_counter() - t0) * 1000

            with status_slot.container():
                status_line("Computing confidence metrics & generating verdict...")

            time.sleep(0.6)

            # 3. Cache results
            st.session_state["last_inference"] = {
                "result": result,
                "pil_image": pil_image,
                "inference_ms": inference_ms,
                "model_key": selected_model_key,
                "meta": model_meta,
                "agg_strategy": agg_strategy,
            }
            st.session_state["run_clicked"] = True

            # 4. Clear status and image swap → rerun to show clean results
            status_slot.empty()
            st.rerun()

    # ── Show cached results ──
    if st.session_state.get("run_clicked") and "last_inference" in st.session_state:
        inf = st.session_state["last_inference"]

        # Re-trigger if model or aggregation strategy changed
        if inf["model_key"] != selected_model_key or inf.get("agg_strategy") != agg_strategy:
            st.session_state["run_clicked"] = False
            del st.session_state["last_inference"]
            st.rerun()

        p_ai = inf["result"]["p_ai"]
        p_real = inf["result"]["p_real"]
        is_ai = p_ai >= threshold

        verdict_badge(is_ai)
        confidence_meter(p_ai, "AI-GENERATED PROBABILITY")
        confidence_meter(p_real, "AUTHENTIC SIGNAL STRENGTH")
        telemetry_row(inf["inference_ms"], inf["pil_image"].size, model_meta["display_name"])

# ── Explainability ────────────────────────────────────────────────────────────
if st.session_state.get("run_clicked") and "last_inference" in st.session_state:
    st.markdown("<br><br>", unsafe_allow_html=True)
    inf = st.session_state["last_inference"]
    active_res = inf["result"]

    section_title(f"Explainability · {xai_mode}")
    st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)

    if xai_mode == "GradCAM" and model_meta["input_type"] == "cnn_patches":
        st.markdown("<p style='color:var(--text-muted); font-size:0.8rem; margin-bottom:1.2rem;'>Grad‑CAM heatmap isolating the most anomalous sector.</p>", unsafe_allow_html=True)
        overlay, max_prob = generate_gradcam_overlay(active_res["model"], inf["pil_image"], active_res["patches"], active_res["patch_probs"], selected_model_key)
        if overlay is not None:
            c1, c2 = st.columns([1, 1.2], gap="large")
            with c1:
                st.image(Image.fromarray(overlay), use_container_width=True, caption=f"P(AI): {max_prob:.2f}")
            with c2:
                st.markdown("""
                <h4 style="margin:0 0 0.5rem 0; font-size:1rem; font-weight:600;">GRAD-CAM ANALYSIS</h4>
                <p style="font-size:0.85rem; color:var(--text-muted); line-height:1.6;">
                    Warm regions (red/yellow) indicate sectors where convolutional filters detected structural anomalies consistent with synthetic generation artifacts.
                </p>
                """, unsafe_allow_html=True)
        else:
            st.error("Grad‑CAM failed. Check model layer compatibility.")

    elif xai_mode == "SHAP" and model_meta["input_type"] == "forensic":
        with st.spinner("Computing Shapley values..."):
            fig = shap_explanation_classical(active_res["model"], active_res["features"])
            c1, c2 = st.columns([1.2, 1], gap="large")
            with c1:
                st.pyplot(fig)
            with c2:
                st.markdown("""
                <h4 style="margin:0 0 0.5rem 0; font-size:1rem; font-weight:600;">SHAPLEY IMPORTANCE</h4>
                <p style="font-size:0.85rem; color:var(--text-muted); line-height:1.6;">
                    Top features driving the model's classification. Positive values push toward AI-generated; negative values support authentic.
                </p>
                """, unsafe_allow_html=True)
    else:
        st.warning(f"{xai_mode} not available for {model_meta['display_name']}.")

    st.markdown("</div>", unsafe_allow_html=True)