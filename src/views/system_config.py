import streamlit as st
import numpy as np
import tempfile
import os

from config.config import WLASL_100_LABELS, SEQ_LEN, N_FEATURES
from src.model import load_model

def render_system_config():
    st.subheader("⚙️ Cấu hình hệ thống")
    st.markdown("Thay đổi các cài đặt về mô hình nhận diện, tham số độ tin cậy và cấu hình thư viện MediaPipe.")
    st.divider()
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 🤖 Mô hình & Nhãn")
        
        st.session_state.model_path = st.text_input(
            "Đường dẫn model (.keras)",
            value=st.session_state.model_path,
            help="File .keras hoặc SavedModel directory"
        )

        uploaded_model = st.file_uploader("Hoặc upload model:", type=["keras"])
        if uploaded_model:
            tmp_dir = tempfile.mkdtemp()
            uploaded_model_path = os.path.join(tmp_dir, "model.keras")
            with open(uploaded_model_path, "wb") as f:
                f.write(uploaded_model.getbuffer())
            st.session_state.model_path = uploaded_model_path
            st.success("✅ Model đã upload!")

        load_btn = st.button("🔄 Load Model", type="primary", use_container_width=True)
        if load_btn:
            with st.spinner("⏳ Đang load model..."):
                model, err = load_model(st.session_state.model_path)
            if err:
                st.error(f"❌ Lỗi load model: {err}")
            else:
                st.session_state.model = model
                st.success("✅ Model loaded!")
                # Warmup
                dummy = np.zeros((1, SEQ_LEN, N_FEATURES), dtype=np.float32)
                model.predict(dummy, verbose=0)
                st.info("🔥 Model warmup xong — sẵn sàng demo!")

        st.markdown("**🏷️ Labels:** tự động load từ `label_map.csv`")
        with st.expander("Xem tất cả nhãn (WLASL)"):
            for i, lbl in enumerate(WLASL_100_LABELS):
                st.text(f"{i:3d}: {lbl}")

    with col2:
        st.markdown("#### 📊 Tham số nhận diện")
        
        st.session_state.conf_threshold = st.slider(
            "Ngưỡng tin cậy (%)",
            min_value=0,
            max_value=100,
            value=int(st.session_state.conf_threshold * 100)
        ) / 100
        
        st.session_state.show_skeleton = st.checkbox(
            "Hiện skeleton overlay",
            value=st.session_state.show_skeleton
        )
        
        st.session_state.camera_idx = st.number_input(
            "Camera index",
            min_value=0,
            max_value=5,
            value=int(st.session_state.camera_idx)
        )
        
        st.divider()
        st.markdown("#### 🧩 Cấu hình MediaPipe")
        
        st.session_state.mp_det_conf = st.slider(
            "Min Detection Confidence",
            min_value=0.1,
            max_value=1.0,
            value=st.session_state.mp_det_conf,
            step=0.05
        )
        
        st.session_state.mp_track_conf = st.slider(
            "Min Tracking Confidence",
            min_value=0.1,
            max_value=1.0,
            value=st.session_state.mp_track_conf,
            step=0.05
        )
        
        st.session_state.mp_complexity = st.selectbox(
            "Pose Model Complexity",
            [0, 1, 2],
            index=int(st.session_state.mp_complexity),
            help="0: Lite/Nhanh, 1: Full/Cân bằng, 2: Heavy/Chính xác cao"
        )
        
        st.session_state.mp_enhance_contrast = st.checkbox(
            "Tăng tương phản ảnh (Enhance Contrast)",
            value=st.session_state.mp_enhance_contrast,
            help="Hỗ trợ phân biệt tay khi da tay trùng màu nền (không mặc áo, ngược sáng...)"
        )
