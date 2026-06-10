def draw_skeleton(frame, results):
    try:
        import mediapipe as mp
        mp_drawing = mp.solutions.drawing_utils
        mp_holistic = mp.solutions.holistic
        mp_drawing.draw_landmarks(frame, results.pose_landmarks,
                                   mp_holistic.POSE_CONNECTIONS,
                                   mp_drawing.DrawingSpec(color=(0,200,0), thickness=2, circle_radius=2),
                                   mp_drawing.DrawingSpec(color=(0,255,0), thickness=2))
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks,
                                   mp_holistic.HAND_CONNECTIONS,
                                   mp_drawing.DrawingSpec(color=(255,0,0), thickness=2, circle_radius=3),
                                   mp_drawing.DrawingSpec(color=(200,0,0), thickness=2))
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks,
                                   mp_holistic.HAND_CONNECTIONS,
                                   mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=3),
                                   mp_drawing.DrawingSpec(color=(0,0,200), thickness=2))
    except Exception:
        pass
    return frame
