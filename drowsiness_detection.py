# Updated Driver Drowsiness Detection with Adaptive Threshold Calibration
# Replace your existing drowsiness_detection.py with this file.

import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import math
import csv
from datetime import datetime
import pyttsx3

# -------------------- CSV LOG SETUP --------------------
log_file = open("drowsiness_log.csv", mode="w", newline="")
log_writer = csv.writer(log_file)
log_writer.writerow([
    "Timestamp", "EAR", "MAR", "HeadAngle", "Score", "State"
])

# -------------------- ALARM --------------------
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

# -------------------- VOICE --------------------
engine = pyttsx3.init()
engine.setProperty('rate', 170)
last_voice_time = 0
VOICE_COOLDOWN = 3  # seconds

# -------------------- MEDIAPIPE --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# -------------------- LANDMARKS --------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]
NOSE_TIP = 1
CHIN = 152

# -------------------- FUNCTIONS --------------------
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return 0 if C == 0 else (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    width = np.linalg.norm(mouth[2] - mouth[3])
    return 0 if width == 0 else np.linalg.norm(mouth[0] - mouth[1]) / width

def head_angle(nose, chin):
    dy = chin[1] - nose[1]
    dx = chin[0] - nose[0]
    # Tilt relative to vertical axis (in degrees)
    return abs(math.degrees(math.atan2(dx, dy)))

# -------------------- DEFAULT THRESHOLDS --------------------
# These are automatically updated after calibration
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.50
HEAD_DOWN_ANGLE = 25

# Time conditions (in seconds)
EYE_TIME = 3.0
YAWN_TIME = 1.5
HEAD_TIME = 1.5

# -------------------- ADAPTIVE CALIBRATION --------------------
# First ~150 valid frames (~5 seconds) are used to learn your normal values
CALIBRATION_FRAMES = 150
ear_values = []
mar_values = []
is_calibrated = False

# -------------------- STATE --------------------
eye_start = None
yawn_start = None
head_start = None
alarm_on = False
#---------eye----
eye_closure_count = 0
eye_event_detected = False

# -------- YAWN TRACKING --------
yawn_count = 0
last_yawn_detected = False

# -------------------- ANALYTICS --------------------
total_frames = 0
drowsy_frames = 0
alert_count = 0
total_ear = 0

# -------------------- CAMERA --------------------
cap = cv2.VideoCapture(0)

print("Starting Driver Drowsiness Detection...")
print("Please look straight at the camera for 5 seconds for automatic calibration.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    drowsy_score = 0
    state = "Normal"
    ear = mar = angle = 0

    total_frames += 1

    if results.multi_face_landmarks:
        # Process only one face
        face = results.multi_face_landmarks[0]
        h, w, _ = frame.shape

        # -------- EYES --------
        left_eye = np.array([
            [int(face.landmark[i].x * w), int(face.landmark[i].y * h)]
            for i in LEFT_EYE
        ])
        right_eye = np.array([
            [int(face.landmark[i].x * w), int(face.landmark[i].y * h)]
            for i in RIGHT_EYE
        ])
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2
        total_ear += ear

        # -------- MOUTH --------
        mouth = np.array([
            [int(face.landmark[i].x * w), int(face.landmark[i].y * h)]
            for i in MOUTH
        ])
        mar = mouth_aspect_ratio(mouth)

        # -------- HEAD --------
        nose = [
            int(face.landmark[NOSE_TIP].x * w),
            int(face.landmark[NOSE_TIP].y * h)
        ]
        chin = [
            int(face.landmark[CHIN].x * w),
            int(face.landmark[CHIN].y * h)
        ]
        angle = head_angle(nose, chin)

        # ==========================================================
        # CALIBRATION PHASE (FIRST ~5 SECONDS)
        # ==========================================================
        if not is_calibrated:
            # Collect stable values only
            if 0.1 < ear < 0.5 and 0.1 < mar < 1.0:
                ear_values.append(ear)
                mar_values.append(mar)

            remaining = max(0, CALIBRATION_FRAMES - len(ear_values))

            cv2.putText(
                frame,
                f"Calibrating... {remaining} frames",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            if len(ear_values) >= CALIBRATION_FRAMES:
                avg_ear_cal = sum(ear_values) / len(ear_values)
                avg_mar_cal = sum(mar_values) / len(mar_values)

                # Personalized thresholds
                EAR_THRESHOLD = avg_ear_cal * 0.75
                MAR_THRESHOLD = avg_mar_cal * 1.30

                # Keep thresholds within safe limits
                EAR_THRESHOLD = max(0.18, min(EAR_THRESHOLD, 0.30))
                MAR_THRESHOLD = max(0.45, min(MAR_THRESHOLD, 0.80))

                is_calibrated = True

                print("\nCalibration Complete!")
                print(f"Average EAR: {avg_ear_cal:.3f}")
                print(f"Average MAR: {avg_mar_cal:.3f}")
                print(f"EAR Threshold: {EAR_THRESHOLD:.3f}")
                print(f"MAR Threshold: {MAR_THRESHOLD:.3f}")
                print(f"Head Angle Threshold: {HEAD_DOWN_ANGLE} degrees")

        # ==========================================================
        # DETECTION PHASE
        # ==========================================================
        else:
            # -------- EYE DETECTION --------
            # -------- EYE DETECTION --------
            if ear < EAR_THRESHOLD:
                if eye_start is None:
                    eye_start = time.time()

                # If eyes remain closed for 5 seconds
                if time.time() - eye_start >= EYE_TIME:

                    # Count only once per eye-closure event
                    if not eye_event_detected:
                        eye_closure_count += 1
                        eye_event_detected = True
                        print(f"Eye Closure Count: {eye_closure_count}")

                    # First and second time -> warning only
                    if eye_closure_count < 3:
                        state = "Warning"
                        drowsy_score = 2

                        cv2.putText(
                            frame,
                            "WARNING! EYES CLOSED",
                            (40, 250),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 255, 255),
                            3
                        )

                    # Third time and onwards -> critical alert
                    else:
                        state = "Critical"
                        drowsy_score = 3

                        cv2.putText(
                            frame,
                            "CRITICAL ALERT!",
                            (40, 250),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            3
                        )

                        # Play alarm sound
                        if not alarm_on:
                            pygame.mixer.music.play(-1)   # continuous alarm
                            alarm_on = True

                        # Voice alert
                        current_time = time.time()
                        if current_time - last_voice_time > VOICE_COOLDOWN:
                            engine.say(
                                "Please wake up. You are feeling drowsy. Stay alert."
                            )
                            engine.runAndWait()
                            last_voice_time = current_time

            else:
                # Eyes reopened -> reset timer for next event
                eye_start = None
                eye_event_detected = False

                # Stop alarm when eyes are open again
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False
            # -------- YAWN DETECTION --------
            if mar > MAR_THRESHOLD:
                if yawn_start is None:
                    yawn_start = time.time()

                if time.time() - yawn_start >= YAWN_TIME:
                    drowsy_score += 1

                    # Show warning message for every yawn
                    cv2.putText(
                        frame,
                        "YAWNING DETECTED!",
                        (40, 250),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 255),
                        3
                    )

                    # Count only one yawn per event
                    if not last_yawn_detected:
                        yawn_count += 1
                        last_yawn_detected = True

                        print(f"Yawn Count: {yawn_count}")

                        # Trigger alert only from 3rd yawn onwards
                        if yawn_count >= 3:
                            cv2.putText(
                                frame,
                                "FREQUENT YAWNING!",
                                (40, 290),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.0,
                                (0, 0, 255),
                                3
                            )

                            # Play short alert sound once
                            pygame.mixer.music.play()

                            # Voice alert
                            current_time = time.time()
                            if current_time - last_voice_time > VOICE_COOLDOWN:
                                engine.say("You are yawning frequently. Please stay alert.")
                                engine.runAndWait()
                                last_voice_time = current_time
            else:
                yawn_start = None
                last_yawn_detected = False

            # -------- HEAD TILT DETECTION --------
            if angle > HEAD_DOWN_ANGLE:
                if head_start is None:
                    head_start = time.time()
                if time.time() - head_start >= HEAD_TIME:
                    drowsy_score += 1
            else:
                head_start = None

            # -------- COUNT --------
            if drowsy_score >= 3:
                drowsy_frames += 1
                alert_count += 1

            # -------- ALERT --------
            if drowsy_score >= 3:
                state = "Critical"

                cv2.putText(
                    frame,
                    "CRITICAL ALERT!",
                    (40, 220),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3
                )

                if not alarm_on:
                    pygame.mixer.music.play(-1)
                    alarm_on = True

                current_time = time.time()
                if current_time - last_voice_time > VOICE_COOLDOWN:
                    for _ in range(3):
                        engine.say("Wake up! You are drowsy")
                    engine.runAndWait()
                    last_voice_time = current_time

            elif drowsy_score == 2:
                state = "Warning"

                cv2.putText(
                    frame,
                    "WARNING!",
                    (40, 220),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 255),
                    3
                )

                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False

            else:
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False

        # -------------------- DISPLAY --------------------
        cv2.putText(
            frame,
            f"EAR: {ear:.3f} (T:{EAR_THRESHOLD:.3f})",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"MAR: {mar:.3f} (T:{MAR_THRESHOLD:.3f})",
            (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Head: {angle:.1f} deg",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Score: {drowsy_score}",
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2
        )

        cv2.putText(
            frame,
            f"State: {state}",
            (30, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # -------------------- LOG --------------------
        if is_calibrated:
            log_writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                round(ear, 3),
                round(mar, 3),
                round(angle, 2),
                drowsy_score,
                state
            ])

    else:
        cv2.putText(
            frame,
            "No Face Detected",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        # Reset timers when face is lost
        eye_start = None
        yawn_start = None
        head_start = None

        if alarm_on:
            pygame.mixer.music.stop()
            alarm_on = False

    cv2.imshow("Driver Drowsiness Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# -------------------- FINAL ANALYTICS --------------------
avg_ear = total_ear / total_frames if total_frames > 0 else 0

print("\n----- DRIVER ANALYTICS -----")
print("Total Frames:", total_frames)
print("Drowsy Frames:", drowsy_frames)
print("Total Alerts:", alert_count)
print("Average EAR:", round(avg_ear, 3))

# -------------------- CLEANUP --------------------
cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
log_file.close()
face_mesh.close()