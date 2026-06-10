import numpy as np
import cv2
from config.config import (
    POSE_LANDMARK_INDICES, FACE_LANDMARK_INDICES, N_POSE, N_HAND, N_FACE_KP,
    POSE_END, LHAND_END, RHAND_END, FACE_END
)

def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    Tăng cường độ tương phản cục bộ bằng thuật toán CLAHE trên kênh màu L (LAB space).
    Giúp MediaPipe dễ dàng nhận diện bàn tay trong điều kiện ngược sáng hoặc trùng màu da nền.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a_channel, b_channel))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def extract_keypoints(results) -> np.ndarray:
    if results.pose_landmarks:
        pose = np.array([
            [results.pose_landmarks.landmark[i].x,
             results.pose_landmarks.landmark[i].y,
             results.pose_landmarks.landmark[i].z]
            for i in POSE_LANDMARK_INDICES
        ]).flatten()
    else:
        pose = np.zeros(N_POSE * 3)

    if results.left_hand_landmarks:
        lhand = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.left_hand_landmarks.landmark
        ]).flatten()
    else:
        lhand = np.zeros(N_HAND * 3)

    if results.right_hand_landmarks:
        rhand = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.right_hand_landmarks.landmark
        ]).flatten()
    else:
        rhand = np.zeros(N_HAND * 3)

    if results.face_landmarks:
        face = np.array([
            [results.face_landmarks.landmark[i].x,
             results.face_landmarks.landmark[i].y,
             results.face_landmarks.landmark[i].z]
            for i in FACE_LANDMARK_INDICES
        ]).flatten()
    else:
        face = np.zeros(N_FACE_KP * 3)

    return np.concatenate([pose, lhand, rhand, face]).astype(np.float32)

def interpolate_missing_keypoints(sequence: np.ndarray) -> np.ndarray:
    """
    Nội suy các keypoints bị mất (khi giá trị bằng 0) cho Pose, Left Hand, Right Hand và Face.
    Sử dụng nội suy tuyến tính (linear interpolation) cho các khoảng trống ở giữa,
    và lấp đầy bằng giá trị biên (nearest/constant fill) ở hai đầu.
    """
    T = sequence.shape[0]
    seq_clean = sequence.copy()
    
    parts = [
        (0, POSE_END * 3),               # Pose
        (POSE_END * 3, LHAND_END * 3),   # Left Hand
        (LHAND_END * 3, RHAND_END * 3),  # Right Hand
        (RHAND_END * 3, FACE_END * 3),   # Face
    ]
    
    all_idxs = np.arange(T)
    
    for start_col, end_col in parts:
        part_slice = seq_clean[:, start_col:end_col]
        # Kiểm tra xem bộ phận có xuất hiện trong frame không (bất kỳ giá trị nào khác 0)
        detected = np.any(part_slice != 0, axis=1)
        valid_idxs = np.where(detected)[0]
        
        if len(valid_idxs) == 0:
            # Không phát hiện thấy bộ phận này trong toàn bộ chuỗi -> giữ nguyên là 0
            continue
        if len(valid_idxs) == T:
            # Phát hiện đầy đủ -> không cần nội suy
            continue
            
        for col in range(start_col, end_col):
            # np.interp tự động lấp đầy tuyến tính ở giữa và giữ nguyên giá trị biên ở 2 đầu (extrapolate constant)
            seq_clean[:, col] = np.interp(all_idxs, valid_idxs, seq_clean[valid_idxs, col])
            
    return seq_clean

def smooth_keypoints(sequence: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Áp dụng bộ lọc trung bình động (moving average) để giảm nhiễu/jitter cho chuỗi keypoints.
    """
    if window_size <= 1 or sequence.shape[0] < window_size:
        return sequence
    
    smoothed = sequence.copy()
    half_w = window_size // 2
    T = sequence.shape[0]
    
    for t in range(T):
        start = max(0, t - half_w)
        end = min(T, t + half_w + 1)
        smoothed[t] = np.mean(sequence[start:end], axis=0)
        
    return smoothed

