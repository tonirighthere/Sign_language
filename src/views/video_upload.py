import streamlit as st
import cv2
import numpy as np
import os
import tempfile
from config.config import SEQ_LEN
from src.keypoints import extract_keypoints
from src.model import predict

def render_video_upload():
    st.subheader("🎬 Upload Video để nhận diện")
    st.markdown("Upload video quay sẵn — hệ thống sẽ extract skeleton và dự đoán ký hiệu.")
    
    uploaded_video = st.file_uploader(
        "Chọn video:",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader"
    )
    
    if uploaded_video is not None:
        tdir = tempfile.mkdtemp()
        vid_path = os.path.join(tdir, uploaded_video.name)
        with open(vid_path, "wb") as f:
            f.write(uploaded_video.getbuffer())
            
        st.video(uploaded_video)
        
        predict_btn = st.button("🔍 Nhận diện", type="primary", use_container_width=True)
        
        if predict_btn:
            if st.session_state.model is None:
                st.warning("⚠️ Hãy load model trước ở sidebar!")
            else:
                try:
                    import mediapipe as mp
                    mp_holistic = mp.solutions.holistic
                    
                    with st.spinner("⏳ Đang xử lý video..."):
                        cap = cv2.VideoCapture(vid_path)
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps = cap.get(cv2.CAP_PROP_FPS) or 25
                        
                        raw_keypoints = []
                        prog = st.progress(0, text="Đang extract keypoints...")
                        
                        with mp_holistic.Holistic(
                            min_detection_confidence=0.5,
                            min_tracking_confidence=0.5,
                        ) as holistic:
                            frame_idx = 0
                            while True:
                                ret, frame = cap.read()
                                if not ret:
                                    break
                                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                results = holistic.process(rgb)
                                kp = extract_keypoints(results)
                                raw_keypoints.append(kp)
                                frame_idx += 1
                                if total_frames > 0:
                                    prog.progress(
                                        min(frame_idx / total_frames, 1.0),
                                        text=f"Đang extract keypoints... {frame_idx}/{total_frames}"
                                    )
                        cap.release()
                        prog.empty()
                        
                        n_frames = len(raw_keypoints)
                        if n_frames < 5:
                            st.error("❌ Video quá ngắn hoặc không đọc được frame nào!")
                        else:
                            top5 = predict(st.session_state.model, raw_keypoints)
                            
                            if not top5:
                                st.warning("⚠️ Không phát hiện đủ cử chỉ tay hoạt động trong video!")
                                top5 = [("Không nhận dạng được", 0.0)]
                                
                            top_label, top_conf = top5[0]
                            st.markdown(f"""
                            <div class="top1-card">
                                <div style="font-size:0.9rem; color:#555; margin-bottom:6px">
                                    🏆 Dự đoán hàng đầu
                                </div>
                                <div style="font-size:2.2rem; font-weight:900; letter-spacing:3px">
                                    🤟 {top_label.upper()}
                                </div>
                                <div style="font-size:1rem; margin-top:8px; color:#2e7d32; font-weight:600">
                                    Độ tin cậy: {top_conf*100:.1f}%
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown("**Top-5 dự đoán:**")
                            for rank, (label, conf) in enumerate(top5):
                                bar_color = "#2e7d32" if rank == 0 else "#1f77b4"
                                st.markdown(f"""
                                <div class="pred-card" style="border-left-color:{bar_color}">
                                    <div style="display:flex; justify-content:space-between; align-items:center">
                                        <span style="font-weight:700; font-size:1.05rem">
                                            #{rank+1} &nbsp; {label}
                                        </span>
                                        <span style="font-weight:700; color:{bar_color}">
                                            {conf*100:.1f}%
                                        </span>
                                    </div>
                                    <div style="background:#ddd; border-radius:4px; height:6px; margin-top:6px">
                                        <div style="background:{bar_color}; width:{conf*100:.1f}%;
                                                    height:6px; border-radius:4px"></div>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                                
                            st.caption(f"ℹ️ Video gốc: {n_frames} frames ({fps:.0f} fps) → interpolate về {SEQ_LEN} frames")
                except ImportError:
                    st.error("❌ Thiếu thư viện! Cài: `pip install mediapipe scipy`")
                except Exception as e:
                    st.error(f"❌ Lỗi xử lý video: {e}")
                finally:
                    try:
                        os.remove(vid_path)
                    except Exception:
                        pass
