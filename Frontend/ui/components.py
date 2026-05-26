import streamlit as st
import streamlit.components.v1 as components
import base64
from io import BytesIO
from PIL import Image


def section_title(title: str):
    st.markdown(f"""
    <div style="margin: 1.5rem 0 0.8rem 0;">
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; 
                     color:var(--text-muted); letter-spacing:0.15em; font-weight:700; text-transform:uppercase;">
            {title}
        </span>
        <div style="height: 1px; background: rgba(255, 255, 255, 0.08); margin-top: 0.4rem; width: 100%;"></div>
    </div>
    """, unsafe_allow_html=True)


def show_image(pil_image: Image.Image):
    """Simply shows the uploaded image using native st.image. Always works."""
    st.image(pil_image, use_container_width=True)


def show_image_with_scanner(pil_image: Image.Image):
    """Shows the image inside a self-contained HTML iframe with a green laser scanning over it.
    Uses streamlit.components.v1.html so the base64 string is rendered inside an iframe
    and never leaks as raw text onto the page."""
    
    buffered = BytesIO()
    pil_image.save(buffered, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buffered.getvalue()).decode()
    
    w, h = pil_image.size
    # Calculate aspect ratio to set iframe height proportionally
    aspect = h / w
    # We'll let the image be 100% width inside the iframe; height is auto
    
    html_code = f"""
    <html>
    <head>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ background: transparent; overflow: hidden; }}
        .scanner-wrap {{
            position: relative;
            width: 100%;
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 6px;
            overflow: hidden;
        }}
        .scanner-wrap img {{
            display: block;
            width: 100%;
            height: auto;
        }}
        .laser {{
            position: absolute;
            top: 0; left: 0;
            width: 100%;
            height: 3px;
            background: linear-gradient(90deg, rgba(0,230,118,0) 0%, rgba(0,230,118,1) 50%, rgba(0,230,118,0) 100%);
            box-shadow: 0 0 15px rgba(0,230,118,0.9), 0 0 40px rgba(0,230,118,0.3);
            animation: scan 2s linear infinite;
            z-index: 10;
        }}
        @keyframes scan {{
            0% {{ top: 0%; opacity: 0; }}
            5% {{ opacity: 1; }}
            95% {{ opacity: 1; }}
            100% {{ top: 100%; opacity: 0; }}
        }}
    </style>
    </head>
    <body>
        <div class="scanner-wrap">
            <div class="laser"></div>
            <img src="data:image/jpeg;base64,{img_b64}" />
        </div>
    </body>
    </html>
    """
    
    # Estimate height for the iframe based on a reasonable display width (~600px)
    estimated_height = int(600 * aspect) + 20
    components.html(html_code, height=estimated_height, scrolling=False)


def verdict_badge(is_ai: bool):
    badge_title = "ANOMALOUS (AI-GENERATED)" if is_ai else "AUTHENTIC (REAL IMAGE)"
    dot_color = "#FF3B30" if is_ai else "#00E676"
    bg_color = "rgba(255, 59, 48, 0.07)" if is_ai else "rgba(0, 230, 118, 0.07)"
    border_color = "rgba(255, 59, 48, 0.2)" if is_ai else "rgba(0, 230, 118, 0.2)"
    pulse_name = "pulse-red" if is_ai else "pulse-green"
    
    ecg_path = "M0 12 l3-4 l2 10 l3-14 l3 20 l2-10 l3 14 l2-18 l3 10 l2-4 h24" if is_ai \
        else "M0 12 h14 l2-5 l2 14 l2-17 l2 10 l1 2 h27"

    st.markdown(f"""
    <style>
    @keyframes {pulse_name} {{ 0% {{ box-shadow: 0 0 0 0 {dot_color}aa; }} 70% {{ box-shadow: 0 0 0 5px {dot_color}00; }} 100% {{ box-shadow: 0 0 0 0 {dot_color}00; }} }}
    </style>
    <div style="background:{bg_color}; border:1px solid {border_color}; border-radius:6px; padding:1.1rem 1.4rem; display:flex; align-items:center; justify-content:space-between; margin-bottom:1.5rem;">
        <div style="display:flex; align-items:center;">
            <div style="width:8px; height:8px; background:{dot_color}; border-radius:50%; margin-right:12px; box-shadow:0 0 6px {dot_color}; animation:{pulse_name} 2s infinite;"></div>
            <div>
                <div style="font-family:'Inter',sans-serif; color:#FFF; font-size:1.1rem; font-weight:600; letter-spacing:0.05em; text-transform:uppercase;">{badge_title}</div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:var(--text-muted); margin-top:2px; letter-spacing:0.1em;">DIAGNOSTIC CORE VERDICT</div>
            </div>
        </div>
        <div style="display:flex; align-items:center;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:var(--text-muted); letter-spacing:0.1em; margin-right:8px;">SIGNAL</span>
            <svg width="60" height="24" viewBox="0 0 60 24" fill="none">
                <path d="{ecg_path}" stroke="{dot_color}" stroke-width="1.5" class="ecg-wave-svg"/>
            </svg>
        </div>
    </div>
    """, unsafe_allow_html=True)


def confidence_meter(value: float, label: str):
    pct = int(value * 100)
    st.markdown(f"""
    <div style="margin-top:1.2rem; background:rgba(22,24,30,0.4); padding:0.8rem 1rem; border:1px solid rgba(255,255,255,0.04); border-radius:4px;">
        <div style="display:flex; justify-content:space-between; margin-bottom:0.5rem; align-items:center;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:var(--text-muted); letter-spacing:0.05em;">{label}</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#FFF; font-weight:700;">{pct}%</span>
        </div>
        <div style="width:100%; background:rgba(255,255,255,0.06); height:3px; border-radius:2px; overflow:hidden;">
            <div style="width:{pct}%; background:#FFF; height:100%; box-shadow:0 0 8px rgba(255,255,255,0.5); border-radius:2px;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def telemetry_row(latency: float, img_size: tuple, model_name: str):
    st.markdown(f"""
    <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:1rem; margin-top:1.5rem;
                font-family:'JetBrains Mono',monospace; font-size:0.7rem;
                background:rgba(15,17,24,0.4); border:1px solid rgba(255,255,255,0.05);
                border-radius:6px; padding:1rem 1.2rem;">
        <div style="border-right:1px solid rgba(255,255,255,0.08); padding-right:0.5rem;">
            <span style="color:var(--text-muted); letter-spacing:0.05em; display:block; margin-bottom:2px;">LATENCY</span>
            <span style="color:#FFF; font-weight:700; font-size:0.85rem;">{latency:.1f} ms</span>
        </div>
        <div style="border-right:1px solid rgba(255,255,255,0.08); padding:0 0.5rem;">
            <span style="color:var(--text-muted); letter-spacing:0.05em; display:block; margin-bottom:2px;">DIMENSIONS</span>
            <span style="color:#FFF; font-weight:700; font-size:0.85rem;">{img_size[0]}×{img_size[1]}</span>
        </div>
        <div style="padding-left:0.5rem;">
            <span style="color:var(--text-muted); letter-spacing:0.05em; display:block; margin-bottom:2px;">ENGINE</span>
            <span style="color:#FFF; font-weight:700; font-size:0.85rem;">{model_name}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def model_selector(registry: dict) -> str:
    options = list(registry.keys())
    display_options = [registry[k]["display_name"] for k in options]
    st.markdown('<label style="font-family:\'JetBrains Mono\',monospace; font-size:0.7rem; color:var(--text-muted); letter-spacing:0.05em; font-weight:700; display:block; margin-bottom:6px;">CLASSIFICATION ENGINE</label>', unsafe_allow_html=True)
    sel = st.selectbox("CLASSIFICATION ENGINE", display_options, index=0, label_visibility="collapsed")
    return options[display_options.index(sel)]


def xai_mode_selector(available_modes: list) -> str:
    st.markdown('<label style="font-family:\'JetBrains Mono\',monospace; font-size:0.7rem; color:var(--text-muted); letter-spacing:0.05em; font-weight:700; display:block; margin-bottom:6px;">EXPLAINABILITY METHOD</label>', unsafe_allow_html=True)
    return st.selectbox("EXPLAINABILITY METHOD", available_modes, index=0, label_visibility="collapsed")


def status_line(text: str):
    """Single-line monospace status indicator."""
    st.markdown(f"""
    <p style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:var(--color-scan); letter-spacing:0.05em; margin:0.6rem 0;">
        ▸ {text}
    </p>
    """, unsafe_allow_html=True)