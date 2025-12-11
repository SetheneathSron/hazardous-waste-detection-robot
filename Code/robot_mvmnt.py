import cv2
from ultralytics import YOLO

# Load ONNX model
MODEL_PATH = "/Users/setheneath/Desktop/hazardous_waste_yolo/runs/detect/train/weights/best.onnx"
model = YOLO(MODEL_PATH)

# Class ID → Movement mapping
MOVEMENTS = {
    0: "TURN RIGHT",        # Expired cosmetics
    1: "MOVE FORWARD",      # Expired tablets
    2: "MOVE BACKWARD",     # Syringe
    3: "TURN LEFT"          # Used batteries
}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found!")
    exit()

print("Running robot movement detection... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror camera

    # Run inference
    results = model.predict(frame, imgsz=416, conf=0.25)
    annotated = results[0].plot()  # YOLO boxes, labels, accuracy

    best_box = None
    highest_conf = 0

    # Pick the most confident detection
    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf > highest_conf:
            highest_conf = conf
            best_box = box

    movement_text = "NO OBJECT DETECTED"

    if best_box is not None:
        cls_id = int(best_box.cls[0])
        movement_text = MOVEMENTS.get(cls_id, "UNKNOWN MOVEMENT")

    # --- Pretty Movement Overlay ---
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        f"Movement: {movement_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 255),
        3,
        cv2.LINE_AA
    )

    # Show window
    cv2.imshow("Robot Movement Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
