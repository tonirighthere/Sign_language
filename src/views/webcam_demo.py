import streamlit as st
import cv2
import numpy as np
import time
from collections import deque
from config.config import SEQ_LEN, WLASL_100_LABELS
from src.keypoints import extract_keypoints, enhance_contrast
from src.normalization import build_features
from src.model import predict_with_validation
from src.drawing import draw_skeleton

def render_webcam_demo(conf_threshold: float, show_skeleton: bool, camera_idx: int,
                       detection_confidence: float = 0.5, tracking_confidence: float = 0.5,
                       model_complexity: int = 1, enhance_contrast_flag: bool = False):
    # ─── 1. Side-by-Side Video Feeds ──────────────────────────────────────────
    col_raw, col_bone = st.columns([1, 1])
    
    with col_raw:
        st.subheader("📷 Camera Raw Feed")
        cam_placeholder = st.empty()
        
    with col_bone:
        st.subheader("🦴 Skeleton Diagram")
        bone_placeholder = st.empty()
        
    # Progress bar and status between cameras and results
    progress_bar = st.progress(0, text="Đang chờ frames...")
    status_text  = st.empty()
    st.divider()
    
    # ─── 2. Buttons ────────────────────────────────────────────────────────────
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        start_btn = st.button("▶️ Bắt đầu Demo", use_container_width=True)
    with btn_col2:
        stop_btn = st.button("⏹️ Dừng", use_container_width=True)
        
    # ─── 3. Prediction outputs pushed below ────────────────────────────────────
    col_top1, col_top5, col_history = st.columns([1.5, 1.5, 2.0])
    
    with col_top1:
        st.markdown("<h3 style='color: #2e7d32; font-weight: 700; margin-bottom: 8px;'>🏆 Kết quả chính</h3>", unsafe_allow_html=True)
        top1_placeholder = st.empty()
        
    with col_top5:
        st.markdown("<h3 style='color: #1f77b4; font-weight: 700; margin-bottom: 8px;'>📊 Top-5 khả năng</h3>", unsafe_allow_html=True)
        top5_placeholder = st.empty()
        
    with col_history:
        st.markdown("<h3 style='color: #34495e; font-weight: 700; margin-bottom: 8px;'>📈 Lịch sử nhận diện</h3>", unsafe_allow_html=True)
        history_placeholder = st.empty()
        
    if stop_btn:
        st.session_state.running = False
        st.rerun()
        
    if start_btn:
        if st.session_state.model is None:
            st.warning("⚠️ Hãy load model trước ở sidebar!")
        else:
            st.session_state.running = True
            
    if st.session_state.running and st.session_state.model is not None:
        try:
            import mediapipe as mp
            import platform
            mp_holistic = mp.solutions.holistic
            
            if platform.system() == "Windows":
                cap = cv2.VideoCapture(int(camera_idx), cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(int(camera_idx))
                
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            if not cap.isOpened():
                st.error(f"❌ Không mở được camera {camera_idx}")
                st.session_state.running = False
            else:
                seq_buffer = deque(maxlen=SEQ_LEN)
                predictions = []
                frame_count = 0
                MIN_BUFFER_FOR_PREDICT = SEQ_LEN
                
                with mp_holistic.Holistic(
                    min_detection_confidence=detection_confidence,
                    min_tracking_confidence=tracking_confidence,
                    model_complexity=model_complexity,
                ) as holistic:
                    
                    while st.session_state.running:
                        ret, frame = cap.read()
                        if not ret:
                            status_text.warning("⚠️ Không nhận được frame từ camera")
                            break
                            
                        frame = cv2.flip(frame, 1)
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        
                        # Tăng cường độ tương phản nếu được bật (hữu ích khi ngược sáng, trùng màu da nền)
                        if enhance_contrast_flag:
                            mp_rgb = enhance_contrast(rgb)
                        else:
                            mp_rgb = rgb
                        
                        # Process keypoints
                        results = holistic.process(mp_rgb)
                        kp = extract_keypoints(results)
                        seq_buffer.append(kp)
                        frame_count += 1
                        
                        # Tạo sơ đồ xương trên nền đen
                        bone_frame = np.zeros_like(frame)
                        if show_skeleton:
                            bone_frame = draw_skeleton(bone_frame, results)
                        bone_rgb = cv2.cvtColor(bone_frame, cv2.COLOR_BGR2RGB)
                        
                        n_frames = len(seq_buffer)
                        pct = min(n_frames / MIN_BUFFER_FOR_PREDICT, 1.0)
                        progress_bar.progress(pct, text=f"Buffer: {n_frames}/{MIN_BUFFER_FOR_PREDICT} frames")
                        
                        # Thực hiện dự đoán khi đủ cụm 60 frames
                        if n_frames >= SEQ_LEN:
                            raw_probs, is_valid = predict_with_validation(st.session_state.model, seq_buffer, return_probs=True)
                            
                            if is_valid and raw_probs is not None:
                                top5_idx = np.argsort(raw_probs)[::-1][:5]
                                predictions = [(WLASL_100_LABELS[i], float(raw_probs[i])) for i in top5_idx]
                                top_label, top_conf = predictions[0]
                                
                                if top_conf >= conf_threshold:
                                    st.session_state.pred_history.append({
                                        "sign": top_label,
                                        "conf": top_conf,
                                        "time": time.strftime("%H:%M:%S")
                                    })
                                    st.session_state.pred_history = st.session_state.pred_history[-10:]
                            else:
                                predictions = []
                                
                            seq_buffer.clear()
                            
                            # Dừng demo sau 1 lần dự đoán (60 frames)
                            st.session_state.running = False
                            
                        # Đẩy hình ảnh ra hai màn hình riêng biệt
                        cam_placeholder.image(rgb, channels="RGB", use_container_width=True)
                        bone_placeholder.image(bone_rgb, channels="RGB", use_container_width=True)
                        
                        # Hiển thị thông tin dự đoán
                        if predictions:
                            top_label, top_conf = predictions[0]
                            conf_pct = top_conf * 100
                            
                            # Render kết quả chính
                            if top_conf >= conf_threshold:
                                top1_placeholder.markdown(f"""
                                <div class="top1-card">
                                    <div style="font-size:1.8rem; font-weight:800; letter-spacing:2px">
                                        🤟 {top_label.upper()}
                                    </div>
                                    <div style="margin-top:8px;">
                                        <div style="background:#e0e0e0; border-radius:8px; height:8px; width:100%;">
                                            <div style="background:#2e7d32; width:{conf_pct}%; height:8px; border-radius:8px;"></div>
                                        </div>
                                        <div style="text-align:right; font-size:0.8rem; margin-top:4px;">
                                            Độ tin cậy: {conf_pct:.1f}%
                                        </div>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                top1_placeholder.markdown(f"""
                                <div class="status-box" style="background-color: #fff3e0; border-left: 5px solid #ff9800;">
                                    ⏳ Đang nhận diện: <b>{top_label}</b> ({conf_pct:.1f}%) — độ tin cậy thấp
                                </div>
                                """, unsafe_allow_html=True)
                                
                            # Render Top-5 với thanh ngang đẹp mắt
                            top5_html = ""
                            for rank, (label, conf) in enumerate(predictions):
                                bar_color = "#2e7d32" if rank == 0 else "#1f77b4"
                                top5_html += f"""
                                <div class="pred-card" style="border-left-color:{bar_color}; padding:8px 12px; margin-bottom:6px;">
                                    <div style="display:flex; justify-content:space-between; align-items:center">
                                        <span style="font-weight:700; font-size:0.95rem">
                                            #{rank+1} &nbsp; {label}
                                        </span>
                                        <span style="font-weight:700; color:{bar_color}; font-size:0.95rem">
                                            {conf*100:.1f}%
                                        </span>
                                    </div>
                                    <div style="background:#ddd; border-radius:4px; height:4px; margin-top:4px">
                                        <div style="background:{bar_color}; width:{conf*100:.1f}%; height:4px; border-radius:4px"></div>
                                    </div>
                                </div>"""
                            top5_placeholder.markdown(top5_html, unsafe_allow_html=True)
                        else:
                            top5_placeholder.empty()
                            if len(seq_buffer) < MIN_BUFFER_FOR_PREDICT:
                                top1_placeholder.markdown(f"""
                                <div class="status-box" style="background-color: #e3f2fd; border-left: 5px solid #2196f3;">
                                    ⏳ Đang tích lũy frames: {len(seq_buffer)}/{MIN_BUFFER_FOR_PREDICT}
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                top1_placeholder.markdown("""
                                <div class="status-box" style="background-color: #f5f5f5; border-left: 5px solid #9e9e9e;">
                                    👋 Đang chờ ký hiệu... (Hãy đưa tay lên thực hiện ký hiệu)
                                </div>
                                """, unsafe_allow_html=True)
                                
                        # Hiển thị lịch sử nhận diện
                        if st.session_state.pred_history:
                            hist_html = "<div style='font-size:0.85rem'>"
                            for item in reversed(st.session_state.pred_history[-5:]):
                                conf_class = "conf-high" if item['conf'] > 0.7 else "conf-mid" if item['conf'] > 0.5 else "conf-low"
                                hist_html += f"""
                                <div style="padding:4px 8px; margin-bottom:4px;
                                            background:#f5f5f5; border-radius:6px;
                                            color: #000000;
                                            display:flex; justify-content:space-between;">
                                    <span>🤟 <b>{item['sign']}</b></span>
                                    <span class="{conf_class}">{item['conf']*100:.1f}%</span>
                                    <span style="color:#888">{item['time']}</span>
                                </div>"""
                            hist_html += "</div>"
                            history_placeholder.markdown(hist_html, unsafe_allow_html=True)
                            
                        status_text.markdown(
                            f"🟢 **Live** | Frames: {frame_count} | "
                            f"Buffer: {len(seq_buffer)}/{MIN_BUFFER_FOR_PREDICT} | "
                            f"FPS: ~{frame_count/(time.time() - start_time if 'start_time' in dir() else 1):.0f}",
                            unsafe_allow_html=True
                        )
                        
                        if frame_count == 1:
                            start_time = time.time()
                            
                cap.release()
                st.info("⏹️ Demo đã dừng.")
        except ImportError:
            st.error("❌ MediaPipe chưa được cài! Chạy: `pip install mediapipe`")
        except Exception as e:
            st.error(f"❌ Lỗi: {e}")
            st.session_state.running = False
            
    # Quick static test (.npz)
    st.divider()
    with st.expander("🧪 Test nhanh (không cần webcam)"):
        st.markdown("Upload file `.npz` từ dataset để test model:")
        npz_file = st.file_uploader("Upload .npz file:", type=["npz"])
        if npz_file and st.session_state.model:
            data = np.load(npz_file)
            seq  = data["sequence"].astype(np.float32)
            true_label = int(data["label"]) if "label" in data else None
            
            features = build_features(seq)[np.newaxis, ...]
            probs = st.session_state.model(features, training=False)[0].numpy()
            top5_idx = np.argsort(probs)[::-1][:5]
            
            st.markdown("**Kết quả:**")
            if true_label is not None:
                st.info(f"Label thực: **{WLASL_100_LABELS[true_label]}** (class {true_label})")
            for rank, i in enumerate(top5_idx):
                st.write(f"#{rank+1} `{WLASL_100_LABELS[i]}`")
        elif npz_file and not st.session_state.model:
            st.warning("⚠️ Hãy load model trước!")
