import streamlit as st
import cv2
import numpy as np
import random
import time
from collections import deque
from config.config import SEQ_LEN, WLASL_100_LABELS
from src.keypoints import extract_keypoints, enhance_contrast
from src.model import predict
from src.drawing import draw_skeleton

def render_challenge(conf_threshold: float, show_skeleton: bool, camera_idx: int,
                     detection_confidence: float = 0.5, tracking_confidence: float = 0.5,
                     model_complexity: int = 1, enhance_contrast_flag: bool = False):
    st.subheader("🎮 Chế độ thử thách")
    st.markdown("App đưa ra từ → bạn làm ký hiệu → app chấm điểm tự động!")
    
    if st.session_state.model is None:
        st.warning("⚠️ Hãy load model trước ở sidebar để chơi!")
        return
        
    gcol1, gcol2, gcol3 = st.columns([2, 2, 1])
    
    with gcol3:
        st.metric("🏆 Điểm", st.session_state.score)
        st.metric("📊 Tổng", st.session_state.total_attempts)
        if st.session_state.total_attempts > 0:
            acc = st.session_state.score / st.session_state.total_attempts * 100
            st.metric("🎯 Tỉ lệ", f"{acc:.0f}%")
            
    with gcol1:
        if st.session_state.target_word:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1565c0, #0d47a1);
                        border-radius: 16px; padding: 30px; text-align: center;
                        box-shadow: 0 4px 15px rgba(0,0,0,0.2);">
                <div style="color: #90caf9; font-size: 1rem; margin-bottom: 8px;">
                    Hãy thực hiện ký hiệu:
                </div>
                <div style="color: white; font-size: 3rem; font-weight: 900;
                            letter-spacing: 4px;">
                    {st.session_state.target_word.upper()}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: #f5f5f5; border-radius: 16px; padding: 30px;
                        text-align: center; color: #999;">
                <div style="font-size: 2rem;">🤷</div>
                <div>Bấm "Từ mới" để bắt đầu</div>
            </div>
            """, unsafe_allow_html=True)
            
        if st.session_state.last_result:
            res = st.session_state.last_result
            if res["correct"]:
                st.success(f"✅ ĐÚNG! Model nhận ra **{res['pred']}**")
            else:
                st.error(f"❌ SAI! Model nhận ra **{res['pred']}** — cần làm: **{res['target']}**")
                
    with gcol2:
        game_cam      = st.empty()
        game_progress = st.empty()
        game_status   = st.empty()
        
    btn1, btn2, btn3, btn4 = st.columns(4)
    with btn1:
        new_word_btn   = st.button("🎲 Từ mới", use_container_width=True, type="primary")
    with btn2:
        game_start_btn = st.button("📷 Nhận dạng ngay", use_container_width=True)
    with btn3:
        stop_btn       = st.button("⏹️ Dừng", use_container_width=True)
    with btn4:
        reset_btn      = st.button("🔄 Reset điểm", use_container_width=True)
        
    countdown_placeholder = st.empty()
        
    if stop_btn:
        st.session_state.waiting_for_next = False
        st.session_state.auto_start = False
        st.session_state.target_word = None
        st.rerun()
        
    if reset_btn:
        st.session_state.score          = 0
        st.session_state.total_attempts = 0
        st.session_state.last_result    = None
        st.session_state.game_history   = []
        st.session_state.waiting_for_next = False
        st.session_state.auto_start = False
        st.rerun()
        
    if new_word_btn:
        st.session_state.target_word  = random.choice(WLASL_100_LABELS)
        st.session_state.last_result  = None
        st.session_state.waiting_for_next = False
        st.session_state.auto_start = False
        st.rerun()
        
    if game_start_btn and st.session_state.target_word:
        st.session_state.auto_start = True
        
    if st.session_state.get("auto_start", False) and st.session_state.target_word:
        st.session_state.auto_start = False # Reset flag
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
                st.error("❌ Không mở được camera!")
            else:
                seq_buf = deque(maxlen=SEQ_LEN)
                COLLECT_SECONDS = 3
                fps_est   = 20
                max_frames = COLLECT_SECONDS * fps_est
                frame_idx  = 0
                
                game_status.info(f"⏳ Đang thu thập {COLLECT_SECONDS} giây... Hãy làm ký hiệu **{st.session_state.target_word.upper()}**!")
                
                with mp_holistic.Holistic(
                    min_detection_confidence=detection_confidence,
                    min_tracking_confidence=tracking_confidence,
                    model_complexity=model_complexity,
                ) as holistic:
                    while frame_idx < max_frames:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame   = cv2.flip(frame, 1)
                        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        
                        if enhance_contrast_flag:
                            mp_rgb = enhance_contrast(rgb)
                        else:
                            mp_rgb = rgb
                            
                        results = holistic.process(mp_rgb)
                        
                        if show_skeleton:
                            frame = draw_skeleton(frame, results)
                            
                        kp = extract_keypoints(results)
                        seq_buf.append(kp)
                        frame_idx += 1
                        
                        pct       = frame_idx / max_frames
                        remaining = COLLECT_SECONDS - int(frame_idx / fps_est)
                        game_progress.progress(pct, text=f"Thu thập: {remaining}s còn lại...")
                        game_cam.image(rgb, channels="RGB", use_container_width=True)
                        
                cap.release()
                
                if len(seq_buf) == SEQ_LEN:
                    preds = predict(st.session_state.model, seq_buf)
                    if preds:
                        top_label, top_conf = preds[0]
                        top3_labels = [p[0] for p in preds[:3]]
                        is_correct  = st.session_state.target_word in top3_labels
                        
                        st.session_state.total_attempts += 1
                        if is_correct:
                            st.session_state.score += 1
                            
                        st.session_state.last_result = {
                            "correct": is_correct,
                            "pred":    top_label,
                            "conf":    top_conf * 100,
                            "target":  st.session_state.target_word,
                        }
                        st.session_state.game_history.append({
                            "Từ cần làm":  st.session_state.target_word,
                            "Dự đoán":     top_label,
                            "Kết quả":     "✅ Đúng" if is_correct else "❌ Sai",
                        })
                    else:
                        st.session_state.last_result = {
                            "correct": False,
                            "pred": "Không phát hiện cử chỉ tay",
                            "conf": 0.0,
                            "target": st.session_state.target_word,
                        }
                        
                    game_progress.empty()
                    game_status.empty()
                    
                    st.session_state.waiting_for_next = True
                    st.session_state.wait_start_time = time.time()
                    st.rerun()
                else:
                    game_status.warning("⚠️ Không đủ frames, thử lại!")
                    
        except Exception as e:
            st.error(f"❌ Lỗi: {e}")
            
    elif game_start_btn and not st.session_state.target_word:
        st.warning("⚠️ Bấm 'Từ mới' trước!")
        
    if st.session_state.game_history:
        st.divider()
        st.markdown("**📋 Lịch sử vừa chơi:**")
        import pandas as pd
        df = pd.DataFrame(list(reversed(st.session_state.game_history)))
        st.dataframe(df, use_container_width=True, hide_index=True)

    if st.session_state.get("waiting_for_next", False):
        elapsed = time.time() - st.session_state.get("wait_start_time", 0)
        remaining = 5 - int(elapsed)
        if remaining > 0:
            countdown_placeholder.info(f"⏳ Tự động chuyển từ mới sau {remaining} giây... (Bấm 'Từ mới' ở trên để bỏ qua chờ)")
            time.sleep(1)
            st.rerun()
        else:
            st.session_state.waiting_for_next = False
            st.session_state.target_word = random.choice(WLASL_100_LABELS)
            st.session_state.last_result = None
            st.session_state.auto_start = True
            st.rerun()
