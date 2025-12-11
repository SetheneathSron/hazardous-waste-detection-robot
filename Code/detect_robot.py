import cv2
from ultralytics import YOLO

# Load your exported ONNX model
MODEL_PATH = "/Users/setheneath/Desktop/hazardous_waste_yolo/runs/detect/train/weights/best.onnx"
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found!")
    exit()

print("Running ONNX detection test... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror the camera

    # Run inference (Ultralytics handles ONNX outputs automatically)
    results = model.predict(frame, imgsz=416, conf=0.25)

    # results is a list, usually with one element for the frame
    annotated_frame = results[0].plot()  # draws boxes & labels

    cv2.imshow("ONNX Detection Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
