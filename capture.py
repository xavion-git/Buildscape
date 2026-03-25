import cv2
import os
from datetime import datetime

os.makedirs("captures", exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Webcam ready.")
print("SPACE = capture photo")
print("Q     = quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Could not read frame")
        break

    display = frame.copy()
    cv2.putText(display, "SPACE = capture  |  Q = quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)

    cv2.imshow("Camera Capture", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        print("Quitting.")
        break

    elif key == ord(' '):
        filename = f"captures/{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")

        flash = frame.copy()
        flash[:] = (255, 255, 255)
        cv2.imshow("Camera Capture", flash)
        cv2.waitKey(100)

cap.release()
cv2.destroyAllWindows()