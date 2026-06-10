import streamlit as st
import numpy as np
from collections import deque
from config.config import SEQ_LEN, WLASL_100_LABELS, POSE_LM_LEFT_SHOULDER, POSE_LM_RIGHT_SHOULDER
from src.normalization import anchor_normalize_sequence, part_based_normalize, build_features

@st.cache_resource
def load_model(model_path: str):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        return model, None
    except Exception as e:
        return None, str(e)

def is_valid_sequence(seq_buffer: deque, min_valid_frames: float = 0.4) -> bool:
    if len(seq_buffer) < SEQ_LEN:
        return False
    
    valid_frames = 0
    for frame in seq_buffer:
        if frame is not None and isinstance(frame, np.ndarray):
            # Kiểm tra xem vai có được phát hiện không
            left_shoulder_x = frame[POSE_LM_LEFT_SHOULDER * 3]
            right_shoulder_x = frame[POSE_LM_RIGHT_SHOULDER * 3]
            pose_valid = (left_shoulder_x != 0 or right_shoulder_x != 0)
            
            # Kiểm tra xem tay trái hoặc tay phải có được phát hiện không
            lhand = frame[25*3 : 46*3]
            rhand = frame[46*3 : 67*3]
            hand_valid = (np.any(lhand != 0) or np.any(rhand != 0))
            
            if pose_valid or hand_valid:
                valid_frames += 1
    
    return (valid_frames / SEQ_LEN) >= min_valid_frames

def get_hand_attention_score(seq_buffer) -> float:
    raw_list = list(seq_buffer)
    if not raw_list:
        return 0.0
        
    has_hand = []
    hand_vels = []
    
    for i, frame in enumerate(raw_list):
        lhand = frame[25*3 : 46*3]
        rhand = frame[46*3 : 67*3]
        
        lhand_present = np.any(lhand != 0)
        rhand_present = np.any(rhand != 0)
        has_hand.append(lhand_present or rhand_present)
        
        if i > 0:
            prev_frame = raw_list[i-1]
            prev_lhand = prev_frame[25*3 : 46*3]
            prev_rhand = prev_frame[46*3 : 67*3]
            
            lhand_v = 0.0
            if lhand_present and np.any(prev_lhand != 0):
                lhand_v = np.mean(np.abs(lhand - prev_lhand))
                
            rhand_v = 0.0
            if rhand_present and np.any(prev_rhand != 0):
                rhand_v = np.mean(np.abs(rhand - prev_rhand))
                
            hand_vels.append(lhand_v + rhand_v)
            
    presence = np.mean(has_hand)
    motion = np.mean(hand_vels) if hand_vels else 0.0
    attention_score = presence * (1.0 + 100.0 * motion)
    return float(attention_score)

from src.keypoints import interpolate_missing_keypoints, smooth_keypoints

def predict(model, seq_buffer, return_probs=False):
    raw_list = list(seq_buffer)
    
    has_hand = []
    for frame in raw_list:
        lhand = frame[25*3 : 46*3]
        rhand = frame[46*3 : 67*3]
        has_hand.append(np.any(lhand != 0) or np.any(rhand != 0))
    
    hand_indices = [i for i, h in enumerate(has_hand) if h]
    
    if len(hand_indices) < 5:
        return None if return_probs else []
        
    start_idx = hand_indices[0]
    end_idx = hand_indices[-1]
    
    start_idx = max(0, start_idx - 3)
    end_idx = min(len(raw_list) - 1, end_idx + 3)
    
    active_seq = raw_list[start_idx : end_idx + 1]
    active_arr = np.array(active_seq, dtype=np.float32)
    
    # ─── Nội suy và làm mượt keypoints để tránh mất detect tay ───
    active_arr = interpolate_missing_keypoints(active_arr)
    active_arr = smooth_keypoints(active_arr, window_size=3)
    
    anchored_seq = anchor_normalize_sequence(active_arr)
    
    n_active = len(anchored_seq)
    anchored_arr = np.array(anchored_seq, dtype=np.float32)
    if n_active != SEQ_LEN:
        from scipy.interpolate import interp1d
        orig_t = np.linspace(0, 1, n_active)
        target_t = np.linspace(0, 1, SEQ_LEN)
        interp_fn = interp1d(
            orig_t, anchored_arr, axis=0,
            kind="linear", bounds_error=False,
            fill_value="extrapolate"
        )
        interpolated_seq = interp_fn(target_t).astype(np.float32)
    else:
        interpolated_seq = anchored_arr
        
    interp_list = [interpolated_seq[i] for i in range(SEQ_LEN)]
    part_normed_seq = part_based_normalize(interp_list)
    features = build_features(part_normed_seq)
    
    x = features[np.newaxis, ...]
    probs = model(x, training=False)[0].numpy()
    
    if return_probs:
        return probs
        
    top5_idx = np.argsort(probs)[::-1][:5]
    return [(WLASL_100_LABELS[i], float(probs[i])) for i in top5_idx]

def predict_with_validation(model, seq_buffer: deque, return_probs=False):
    if not is_valid_sequence(seq_buffer):
        return (None, False) if return_probs else ([], False)
    
    try:
        res = predict(model, seq_buffer, return_probs=return_probs)
        return res, True
    except Exception:
        return (None, False) if return_probs else ([], False)
