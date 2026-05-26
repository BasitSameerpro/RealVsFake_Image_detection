import streamlit as st

NEURAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

:root {
    --bg-deep: #07080a;
    --bg-panel: rgba(22, 24, 30, 0.45);
    --border-color: rgba(255, 255, 255, 0.07);
    --border-focus: rgba(255, 255, 255, 0.18);
    --text-primary: #ECEFF4;
    --text-muted: #8E95A5;
    --color-authentic: #00E676;
    --color-fake: #FF3B30;
    --color-scan: #00F5FF;
}

body {
    background-color: var(--bg-deep);
    color: var(--text-primary);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background: radial-gradient(circle at 50% 15%, #12141c 0%, #07080a 75%) !important;
}

header[data-testid="stHeader"] {
    background-color: transparent !important;
}

div.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 4rem !important;
    max-width: 1200px !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #0c0d12 !important;
    border-right: 1px solid var(--border-color) !important;
}
section[data-testid="stSidebar"] div.stVerticalBlock {
    padding-top: 1.5rem !important;
}

/* ── Typography ── */
h1, h2, h3, h4, h5, h6 { font-family: 'Inter', sans-serif; font-weight: 600; letter-spacing: -0.02em; color: #FFF; }
p, span, label { font-family: 'Inter', sans-serif; }
code, pre { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }

/* ── Force pointer cursor on ALL selectbox elements ── */
div[data-baseweb="select"], div[data-baseweb="select"] *, div[data-baseweb="select"] input,
div[role="listbox"], div[role="listbox"] *, div[role="option"], div[role="option"] *,
.stSelectbox, .stSelectbox * { cursor: pointer !important; }

/* ── Selectbox styling ── */
div[data-baseweb="select"] {
    background-color: rgba(25, 27, 35, 0.6) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 6px !important;
    font-family: 'Inter', sans-serif !important;
    padding: 2px !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
div[data-baseweb="select"]:hover {
    border-color: var(--border-focus) !important;
    box-shadow: 0 0 12px rgba(255, 255, 255, 0.03) !important;
}
div[data-baseweb="select"] > div { background-color: transparent !important; color: var(--text-primary) !important; border: none !important; }
div[role="listbox"] {
    background-color: #0f1118 !important; border: 1px solid var(--border-color) !important;
    border-radius: 6px !important; box-shadow: 0 10px 30px rgba(0,0,0,0.5) !important;
}
div[role="option"] { font-family: 'Inter', sans-serif !important; color: var(--text-muted) !important; padding: 10px 14px !important; transition: all 0.15s ease !important; }
div[role="option"]:hover, div[role="option"][aria-selected="true"] { background-color: rgba(255,255,255,0.06) !important; color: #FFF !important; }

.stButton>button {
    border-radius: 6px !important; font-family: 'JetBrains Mono', monospace !important;
    transition: all 0.25s cubic-bezier(0.4,0,0.2,1) !important;
    width: 100%;
}
/* Style for primary buttons (like RUN FORENSIC SCAN) */
.stButton>button[data-testid="baseButton-primary"], 
div[data-testid="stBaseButton-primary"] > button {
    background: #FFFFFF !important; color: #07080a !important; border: 1px solid #FFFFFF !important;
    font-size: 0.85rem !important; font-weight: 700 !important; letter-spacing: 0.12em !important;
    padding: 0.75rem 2rem !important; text-transform: uppercase !important;
    box-shadow: 0 4px 15px rgba(255,255,255,0.06) !important;
}
.stButton>button[data-testid="baseButton-primary"]:hover, 
div[data-testid="stBaseButton-primary"] > button:hover {
    background: #07080a !important; color: #FFFFFF !important; border-color: #FFFFFF !important;
    box-shadow: 0 0 22px rgba(255,255,255,0.18) !important; transform: translateY(-1px) !important;
}
.stButton>button[data-testid="baseButton-primary"]:active, 
div[data-testid="stBaseButton-primary"] > button:active { transform: translateY(1px) !important; }

/* Style for secondary buttons (like Demo selection) */
.stButton>button[data-testid="baseButton-secondary"], 
div[data-testid="stBaseButton-secondary"] > button {
    background: rgba(25, 27, 35, 0.6) !important; color: var(--text-primary) !important; 
    border: 1px solid var(--border-color) !important;
    font-size: 0.72rem !important; font-weight: 500 !important; letter-spacing: 0.02em !important;
    padding: 0.5rem 1rem !important;
}
.stButton>button[data-testid="baseButton-secondary"]:hover, 
div[data-testid="stBaseButton-secondary"] > button:hover {
    border-color: var(--border-focus) !important;
    background: rgba(255, 255, 255, 0.05) !important;
    box-shadow: 0 0 12px rgba(255, 255, 255, 0.03) !important;
}

/* ── Sliders ── */
div.stSlider > div[data-baseweb="slider"] > div { background-color: rgba(255,255,255,0.08) !important; height: 4px !important; }
div.stSlider > div[data-baseweb="slider"] > div > div > div { background-color: #FFFFFF !important; }
div.stSlider > div[data-baseweb="slider"] > div > div > div[role="slider"] {
    background-color: #FFFFFF !important; border: 3px solid #0c0d12 !important;
    box-shadow: 0 2px 6px rgba(255,255,255,0.3) !important; width: 16px !important; height: 16px !important;
}

/* ── File uploader ── */
.stFileUploader { border: 1px dashed rgba(255,255,255,0.1) !important; background: rgba(15,17,24,0.3) !important; border-radius: 6px !important; padding: 1rem !important; }
.stFileUploader:hover { border-color: rgba(255,255,255,0.25) !important; }

/* ── Dividers ── */
hr { border: 0 !important; border-top: 1px solid rgba(255,255,255,0.08) !important; margin: 1.5rem 0 !important; }

/* ── Glass panels ── */
.glass-panel {
    background: var(--bg-panel); border: 1px solid var(--border-color); border-radius: 8px;
    padding: 1.5rem; box-shadow: 0 8px 32px 0 rgba(0,0,0,0.35);
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
}

/* ── ECG wave ── */
@keyframes ecg-pulse-anim { 0% { stroke-dashoffset: 160; } 100% { stroke-dashoffset: 0; } }
.ecg-wave-svg { stroke-dasharray: 160; animation: ecg-pulse-anim 1.8s linear infinite; }
</style>
"""

def inject_css():
    st.markdown(NEURAL_CSS, unsafe_allow_html=True)