"""
Live plastic waste detection using laptop's built-in webcam.
Run this after placing your trained best.pt in the same folder.

Install dependencies first:
    pip install ultralytics opencv-python

Run:
    python live_detect.py

Press 'q' to quit the live window.
"""

import cv2
from ultralytics import YOLO

# ---- CONFIG ----
MODEL_PATH = "best.pt"      # your trained model file, must be in the same folder
CAMERA_INDEX = 0            # 0 = laptop's built-in camera (try 1 or 2 if this doesn't work)
CONFIDENCE_THRESHOLD = 0.6  # lower = more detections shown (but more false positives)

def main():
    print("Loading model...")
    model = YOLO(MODEL_PATH)

    print(f"Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"ERROR: Could not open camera at index {CAMERA_INDEX}.")
        print("Try changing CAMERA_INDEX to 1 or 2 and run again.")
        return

    print("Camera opened successfully. Starting live detection...")
    print("Press 'q' in the video window to quit.\n")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to grab frame from camera. Exiting.")
            break

        # Run YOLO inference on the current frame
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # Draw bounding boxes, labels, and confidence scores on the frame
        annotated_frame = results[0].plot()

        # Show detection count in the console for quick monitoring
        num_detections = len(results[0].boxes)
        if num_detections > 0:
            print(f"Detected {num_detections} object(s) in current frame")

        cv2.imshow("Plastic Waste Detection - Live (press 'q' to quit)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()