import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import deque


def run_mask_detection():

    print("🚀 Starting Mask Detection...")

    # ---------------- LOAD MODEL ----------------
    model = load_model("models/mask_detector_best.h5")

    # ---------------- FACE DETECTOR ----------------
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # ---------------- CAMERA ----------------
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ Camera not working")
        return

    # ---------------- SETTINGS ----------------
    IMG_SIZE = 224
    CONF_THRESHOLD = 0.1

    # Smooth predictions
    buffer = deque(maxlen=5)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Resize frame for better FPS
        frame = cv2.resize(frame, (640, 480))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---------------- FACE DETECTION ----------------
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        for (x, y, w, h) in faces:

            padding = 5

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1], x + w + padding)
            y2 = min(frame.shape[0], y + h + padding)

            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # ---------------- PREPROCESS ----------------
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

            face = face.astype("float32")

            # MobileNetV2 preprocessing
            face = preprocess_input(face)

            # Add batch dimension
            face = np.expand_dims(face, axis=0)

            # ---------------- PREDICTION ----------------
            pred = model.predict(face, verbose=0)[0][0]

            buffer.append(pred)

            avg_pred = np.mean(buffer)

            # ---------------- LABEL ----------------
            if avg_pred < CONF_THRESHOLD:

                label = "Mask"

                confidence = (1 - avg_pred) * 100

                color = (0, 255, 0)

            else:

                label = "No Mask"

                confidence = avg_pred * 100

                color = (0, 0, 255)

            print(f"Prediction: {avg_pred:.4f}")

            # ---------------- DRAW ----------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            text = f"{label} ({confidence:.1f}%)"

            cv2.rectangle(frame, (x1, y1 - 30), (x2, y1), color, -1)

            cv2.putText(
                frame,
                text,
                (x1 + 5, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

        cv2.imshow("Mask Detection", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()

    cv2.destroyAllWindows()