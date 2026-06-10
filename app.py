"""
WLASL Sign Language Recognition — Streamlit Demo
Multi-Stream Transformer v5
"""

import streamlit as st
import numpy as np
import tempfile
import os

from config.config import WLASL_100_LABELS, SEQ_LEN, N_FEATURES
from src.model import load_model
from src.views.webcam_demo import render_webcam_demo
from src.views.video_upload import render_video_upload
from src.views.challenge import render_challenge
from src.views.system_config import render_system_config
from src.views.learning import render_learning

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
)

# ─── Initialize Session State ──────────────────────────────────────────────────
if "model"          not in st.session_state: st.session_state.model          = None
if "running"        not in st.session_state: st.session_state.running        = False
if "pred_history"   not in st.session_state: st.session_state.pred_history   = []
if "game_running"   not in st.session_state: st.session_state.game_running   = False
if "target_word"    not in st.session_state: st.session_state.target_word    = None
if "score"          not in st.session_state: st.session_state.score          = 0
if "total_attempts" not in st.session_state: st.session_state.total_attempts = 0
if "last_result"    not in st.session_state: st.session_state.last_result    = None
if "game_history"   not in st.session_state: st.session_state.game_history   = []

# Initializing configuration variables
if "model_path"          not in st.session_state: st.session_state.model_path          = "weights/best_model.keras"
if "conf_threshold"      not in st.session_state: st.session_state.conf_threshold      = 0.50
if "show_skeleton"       not in st.session_state: st.session_state.show_skeleton       = True
if "camera_idx"          not in st.session_state: st.session_state.camera_idx          = 0
if "mp_det_conf"         not in st.session_state: st.session_state.mp_det_conf         = 0.5
if "mp_track_conf"       not in st.session_state: st.session_state.mp_track_conf       = 0.5
if "mp_complexity"       not in st.session_state: st.session_state.mp_complexity       = 1
if "mp_enhance_contrast" not in st.session_state: st.session_state.mp_enhance_contrast = False

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.main-title   { font-size: 2.2rem; font-weight: 700; color: #1f77b4; }
.pred-card    { background: #f0f4ff; color: #000000 !important; border-radius: 12px; padding: 16px;
                border-left: 5px solid #1f77b4; margin-bottom: 8px; }
.top1-card    { background: #e8f5e9; color: #000000 !important; border-radius: 12px; padding: 20px;
                border-left: 5px solid #2e7d32; margin-bottom: 12px; }
.conf-high    { color: #2e7d32; font-weight: bold; }
.conf-mid     { color: #f57c00; font-weight: bold; }
.conf-low     { color: #c62828; font-weight: bold; }
.status-box   { background: #fff3e0; color: #000000 !important; border-radius: 8px; padding: 10px;
                text-align: center; font-size: 1rem; }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🤟 WLASL Sign Language Recognition</div>', unsafe_allow_html=True)
st.divider()

# ─── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 Chức năng")
    selected_view = st.radio(
        "Chọn chế độ hoạt động:",
        [
            "📖 Học từ mới",
            "🎥 Demo Webcam Realtime",
            "🎬 Nhận diện qua Video",
            "🎮 Chế độ thử thách",
            "⚙️ Cấu hình hệ thống"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("### ℹ️ Trạng thái hệ thống")
    if st.session_state.model is not None:
        st.success("🟢 Model: Đã tải thành công")
    else:
        st.warning("🔴 Model: Chưa tải (Vào cấu hình)")
        
    st.markdown(f"**Camera Index:** `{st.session_state.camera_idx}`")
    st.markdown(f"**Ngưỡng tin cậy:** `{int(st.session_state.conf_threshold * 100)}%`")
    st.markdown(f"**Vẽ Skeleton:** `{'Bật' if st.session_state.show_skeleton else 'Tắt'}`")

# Reset running flag if the view changes
if "current_view" not in st.session_state:
    st.session_state.current_view = selected_view
elif st.session_state.current_view != selected_view:
    st.session_state.running = False
    st.session_state.current_view = selected_view

# ─── Main Content Views ────────────────────────────────────────────────────────
if selected_view == "🎥 Demo Webcam Realtime":
    render_webcam_demo(
        st.session_state.conf_threshold,
        st.session_state.show_skeleton,
        st.session_state.camera_idx,
        st.session_state.mp_det_conf,
        st.session_state.mp_track_conf,
        st.session_state.mp_complexity,
        st.session_state.mp_enhance_contrast
    )

elif selected_view == "🎬 Nhận diện qua Video":
    render_video_upload()

elif selected_view == "🎮 Chế độ thử thách":
    render_challenge(
        st.session_state.conf_threshold,
        st.session_state.show_skeleton,
        st.session_state.camera_idx,
        st.session_state.mp_det_conf,
        st.session_state.mp_track_conf,
        st.session_state.mp_complexity,
        st.session_state.mp_enhance_contrast
    )

elif selected_view == "📖 Học từ mới":
    render_learning()

elif selected_view == "⚙️ Cấu hình hệ thống":
    render_system_config()
