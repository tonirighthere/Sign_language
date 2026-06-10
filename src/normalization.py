import numpy as np
from config.config import (
    N_TOTAL_LANDMARKS, POSE_LM_LEFT_SHOULDER, POSE_LM_RIGHT_SHOULDER,
    POSE_END, LHAND_END, RHAND_END, POSE_CONNECTIONS_BONE, HAND_CONNECTIONS,
    N_POSE, N_HAND
)

def anchor_normalize_sequence(keypoints_sequence, num_total_landmarks=N_TOTAL_LANDMARKS):
    out = []
    
    # Tính toán anchor và scale mặc định cấp chuỗi từ các frame có đủ vai
    global_anchors = []
    global_scales = []
    for frame_flat in keypoints_sequence:
        if frame_flat is None or not isinstance(frame_flat, np.ndarray):
            continue
        pts = frame_flat.reshape(num_total_landmarks, 3)
        ls = pts[POSE_LM_LEFT_SHOULDER,  :2]
        rs = pts[POSE_LM_RIGHT_SHOULDER, :2]
        if np.any(ls != 0) and np.any(rs != 0):
            global_anchors.append((ls + rs) / 2.0)
            global_scales.append(np.linalg.norm(rs - ls) + 1e-7)
        elif np.any(ls != 0):
            global_anchors.append(ls)
            global_scales.append(0.15)
        elif np.any(rs != 0):
            global_anchors.append(rs)
            global_scales.append(0.15)
            
    if global_anchors:
        default_anchor = np.mean(global_anchors, axis=0)
        default_scale = np.mean(global_scales)
    else:
        # Nếu cả chuỗi hoàn toàn không nhận diện được vai (ví dụ đứng quá sát camera)
        # Sẽ fallback về trọng tâm của tất cả các keypoints hiện có trong chuỗi (ví dụ tay, mặt)
        all_pts = []
        for frame_flat in keypoints_sequence:
            if frame_flat is None or not isinstance(frame_flat, np.ndarray):
                continue
            pts = frame_flat.reshape(num_total_landmarks, 3)
            valid = pts[:, :2] != 0
            if np.any(valid):
                all_pts.extend(pts[np.any(valid, axis=1), :2])
        if all_pts:
            all_pts = np.array(all_pts)
            min_pt = all_pts.min(axis=0)
            max_pt = all_pts.max(axis=0)
            default_anchor = (min_pt + max_pt) / 2.0
            default_scale = np.linalg.norm(max_pt - min_pt) + 1e-7
        else:
            default_anchor = np.array([0.5, 0.5])
            default_scale = 0.3

    for frame_flat in keypoints_sequence:
        if frame_flat is None or not isinstance(frame_flat, np.ndarray):
            out.append(frame_flat)
            continue

        pts = frame_flat.copy().reshape(num_total_landmarks, 3)
        ls = pts[POSE_LM_LEFT_SHOULDER,  :2]
        rs = pts[POSE_LM_RIGHT_SHOULDER, :2]

        if np.any(ls != 0) and np.any(rs != 0):
            anchor  = (ls + rs) / 2.0
            scale   = np.linalg.norm(rs - ls) + 1e-7
        elif np.any(ls != 0):
            anchor = ls; scale = 0.15
        elif np.any(rs != 0):
            anchor = rs; scale = 0.15
        else:
            # Dùng anchor/scale dự phòng để tránh nhảy vọt tọa độ đột ngột giữa các frame
            anchor = default_anchor
            scale = default_scale

        valid = np.any(pts != 0, axis=1)
        pts[valid, 0] = (pts[valid, 0] - anchor[0]) / scale
        pts[valid, 1] = (pts[valid, 1] - anchor[1]) / scale
        pts[valid, 2] = pts[valid, 2] / scale

        normed = pts.flatten()
        if np.isnan(normed).any() or np.isinf(normed).any():
            out.append(frame_flat.copy())
        else:
            out.append(normed)
    return out

def part_based_normalize(sequence_flat, n_total=N_TOTAL_LANDMARKS, pose_end=POSE_END, lhand_end=LHAND_END, rhand_end=RHAND_END):
    if isinstance(sequence_flat, list):
        arr = np.array([f for f in sequence_flat if f is not None], dtype=np.float32)
    else:
        arr = np.array(sequence_flat, dtype=np.float32)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    T = arr.shape[0]
    seq3d = arr.reshape(T, n_total, 3).copy()

    def _normalize_part(pts_3d):
        valid_mask = np.any(pts_3d[:, :, :2] != 0, axis=2) 
        if valid_mask.sum() < 2:
            return pts_3d

        all_x = pts_3d[:, :, 0][valid_mask]
        all_y = pts_3d[:, :, 1][valid_mask]
        x_min, x_max = all_x.min(), all_x.max()
        y_min, y_max = all_y.min(), all_y.max()
        w = x_max - x_min
        h = y_max - y_min

        result = pts_3d.copy()
        for t in range(T):
            vm = valid_mask[t]
            if vm.sum() == 0:
                continue
            if w > 1e-6:
                result[t, vm, 0] = (result[t, vm, 0] - x_min) / w
            if h > 1e-6:
                result[t, vm, 1] = (result[t, vm, 1] - y_min) / h
        return result

    seq3d[:, :pose_end, :]          = _normalize_part(seq3d[:, :pose_end, :])
    seq3d[:, pose_end:lhand_end, :] = _normalize_part(seq3d[:, pose_end:lhand_end, :])
    seq3d[:, lhand_end:rhand_end, :]= _normalize_part(seq3d[:, lhand_end:rhand_end, :])

    result = seq3d.reshape(T, -1)
    bad = np.isnan(result).any(axis=1) | np.isinf(result).any(axis=1)
    result[bad] = arr[bad]
    return result

def compute_bone_features(seq: np.ndarray) -> np.ndarray:
    T = seq.shape[0]
    seq3d = seq.reshape(T, 77, 3)
    bones = []
    for (i, j) in POSE_CONNECTIONS_BONE:
        bones.append(seq3d[:, j, :] - seq3d[:, i, :])
    for (i, j) in HAND_CONNECTIONS:
        bones.append(seq3d[:, N_POSE + j, :] - seq3d[:, N_POSE + i, :])
    for (i, j) in HAND_CONNECTIONS:
        bones.append(seq3d[:, N_POSE + N_HAND + j, :] - seq3d[:, N_POSE + N_HAND + i, :])
    return np.concatenate(bones, axis=-1).astype(np.float32)

def build_features(seq_raw: np.ndarray) -> np.ndarray:
    seq = np.clip(seq_raw, -5.0, 5.0)
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]
    vel[0]  = vel[1]
    bone = compute_bone_features(seq)
    bone = np.clip(bone, -3.0, 3.0)
    return np.concatenate([seq, vel, bone], axis=-1).astype(np.float32)
