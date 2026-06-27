from ultralytics import YOLO
import cv2

def run_object_detection():
    print("Starting Object Detection...")

    # Load YOLO model (nano version = fast)
    model = YOLO("yolov8s.pt")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    IGNORED_CLASSES = ["person"]  
    ALLOWED_CLASSES = ["cell phone","book", "truck","mouse","remote","sofa","chair","bottle","backpack","motorcycle","keyboard","car","bike","box","pen"]  # Example allowed classes
    CONF_THRESHOLD = 0.3  # Confidence threshold

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        # Run detection
        results = model(frame, verbose=False) # for output in terminal

        # Get detections
        for r in results:
            for box in r.boxes:

                cls_id = int(box.cls.item())
                label = model.names[cls_id]
                conf = box.conf.item()
                text = f"{label} {conf:.2f}"

                if conf < CONF_THRESHOLD:
                    continue

                if label not in ALLOWED_CLASSES:
                    continue

                if label in IGNORED_CLASSES:
                    continue

                

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                            (0, 250, 0), 2)

                cv2.putText(frame, text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 250, 0), 2)

        cv2.imshow("Object Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()