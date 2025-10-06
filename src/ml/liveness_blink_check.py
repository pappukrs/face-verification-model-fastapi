# src/ml/liveness_blink_check.py
import cv2
import mediapipe as mp
import numpy as np
import time

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_indices):
    points = np.array([(landmarks[i].x, landmarks[i].y) for i in eye_indices])
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    return (vertical_1 + vertical_2) / (2.0 * horizontal)

def check_liveness(timeout: int = 10, blink_threshold: float = 0.22):
    """
    Checks if the user blinks at least once within `timeout` seconds.
    Returns True if blink detected, False otherwise.
    """
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

    cap = cv2.VideoCapture(0)
    blink_count = 0
    ear_history = []
    start_time = time.time()

    while time.time() - start_time < timeout:
        success, frame = cap.read()
        if not success:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(frame_rgb)

        if result.multi_face_landmarks:
            landmarks = result.multi_face_landmarks[0].landmark
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
            avg_ear = (left_ear + right_ear) / 2.0
            ear_history.append(avg_ear)

            if len(ear_history) > 2:
                if ear_history[-2] > blink_threshold and avg_ear < blink_threshold:
                    blink_count += 1

        cv2.imshow("Liveness Check", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return blink_count >= 1

# Optional CLI
if __name__ == '__main__':
    live = check_liveness()
    print("Liveness confirmed" if live else "No blink detected — possible spoof")
