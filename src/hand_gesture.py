import cv2
import mediapipe as mp
import time
import os
import math
import pyautogui
import keyboard
import webbrowser

# ================= INIT =================
mp_hands = mp.solutions.hands 
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

# ---------------- CREATE SCREENSHOT FOLDER ----------------
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

tip_ids = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)

cap.set(3, 640)  # width
cap.set(4, 480)  # height

# ================= VARIABLES =================
prev_gesture = ""
stable_gesture = ""
counter = -1

gesture_start_time = None
current_active_gesture = ""
HOLD_TIME = 5  # seconds

# ================= FUNCTIONS =================

def dist(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

def get_fingers(lm):
    fingers = []

    palm_size = dist(lm[0], lm[9])

    # Thumb (distance-based)
    thumb_open = dist(lm[4], lm[2]) > palm_size * 0.4
    fingers.append(1 if thumb_open else 0)

    # Other fingers
    tips = [8, 12, 16, 20]
    for tip in tips:
        if lm[tip].y < lm[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


def get_gesture(fingers,total_fingers):
    count = sum(fingers)

    if count == 0:
        return "Fist "
    elif count == 5:
        return "Open Palm "
    elif count == 1 and fingers[0] == 1:
        return "Thumb "
    elif count == 2 and fingers[1] == 1 and fingers[2] == 1:
        return "peace"
    else:
        return f"{total_fingers} Fingers"


# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    total_fingers = 0
    all_fingers = []    
    gesture = "No Hand"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            lm = hand_landmarks.landmark

            fingers = get_fingers(lm)
            count = sum(fingers)

            total_fingers += count
            all_fingers.append(fingers)
            current_gesture = get_gesture(fingers,total_fingers)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        if all_fingers:
            current_gesture = get_gesture(all_fingers[0],total_fingers)     

        # ================= STABILITY =================
        if current_gesture == prev_gesture:
            counter += 1
        else:
            counter = 0

        if counter > 5:
            stable_gesture = current_gesture

        prev_gesture = current_gesture
        gesture = stable_gesture

        # ================= HOLD LOGIC =================
        if gesture != current_active_gesture:
            current_active_gesture = gesture
            gesture_start_time = time.time()

        else:
            if gesture_start_time is not None:
                elapsed = time.time() - gesture_start_time

                if elapsed > HOLD_TIME:

                    print(f"🔥 Trigger: {gesture}")

                    if gesture == "Open Palm " and count==5:
                        keyboard.send("volume up")

                    elif gesture == "Fist ":
                        keyboard.send("volume down")

                    elif gesture == "Thumb "  :
                        filename = os.path.join(
                            SCREENSHOT_DIR,
                            f"screenshot_{int(time.time())}.png"
                        )

                        time.sleep(0.3)  # small delay (important)
                        pyautogui.screenshot(filename)

                        print(f"📸 Screenshot saved: {filename}")

                    elif gesture == "peace" and count==2:
                        webbrowser.open("https://www.youtube.com/")

                    elif gesture == "3 Fingers" and count==3:
                        webbrowser.open("https://www.google.com/")

                    # Reset to avoid repeat
                    gesture_start_time = None

    # ================= UI =================
    cv2.rectangle(frame, (10, 10), (500, 140), (0, 0, 0), -1)

    cv2.putText(frame,
                f'Gesture: {gesture}',
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2)

    cv2.putText(frame,
                f'Total Fingers: {total_fingers}',
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2)

    # HOLD TIMER DISPLAY
    if gesture_start_time:
        elapsed = int(time.time() - gesture_start_time)
        cv2.putText(frame,
                    f'Hold: {elapsed}s',
                    (350, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2)

    WINDOW_NAME="Hand Gesture Detection"

    cv2.namedWindow(WINDOW_NAME,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 640, 480)
    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()