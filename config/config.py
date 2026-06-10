import os
import csv

SEQ_LEN     = 60
NUM_CLASSES = 100
N_RAW       = 231   # 77 joints × 3
N_VEL       = 231
N_POSE      = 25
N_HAND      = 21
N_FACE_KP   = 10
N_TOTAL_LANDMARKS = 77

POSE_LM_LEFT_SHOULDER  = 11
POSE_LM_RIGHT_SHOULDER = 12
POSE_END   = 25
LHAND_END  = 46
RHAND_END  = 67
FACE_END   = 77

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]
POSE_CONNECTIONS_BONE = [
    (11,13),(13,15),
    (12,14),(14,16),
    (11,12),
]
N_BONES    = (len(POSE_CONNECTIONS_BONE) + len(HAND_CONNECTIONS) * 2) * 3  # 135
N_FEATURES = N_RAW + N_VEL + N_BONES  # 597

POSE_LANDMARK_INDICES = list(range(25))
FACE_LANDMARK_INDICES = [1, 13, 14, 61, 291, 33, 263, 107, 336, 152]

def load_label_map(csv_path: str = "weights/label_map.csv") -> list:
    labels = [f"class_{i}" for i in range(NUM_CLASSES)]
    if not os.path.exists(csv_path):
        return labels
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["ID"])
            if idx < NUM_CLASSES:
                labels[idx] = row["Word"]
    return labels

WLASL_100_LABELS = load_label_map("weights/label_map.csv")
