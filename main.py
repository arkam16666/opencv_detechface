import cv2 as cv
import os
from datetime import datetime
face_cascade = cv.CascadeClassifier(
    cv.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

SAVE_DIR = "Images"
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv.VideoCapture(0)
saved = False 
prev_count = 0  

if not cap.isOpened():
    print("no camera found")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("no image found")
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )


    current_count = len(faces)

    if current_count != prev_count:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{SAVE_DIR}/person_{timestamp}.jpg"

        cv.imwrite(filename, frame)
        print(f"saved {filename} (count: {prev_count} -> {current_count})")

        prev_count = current_count
    

    if len(faces) == 0:
        saved = False

    if len(faces) > 0:
        cv.putText(
            frame,
            f"Detect: {len(faces)} Person Found",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

        cv.putText(
            frame,
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            (20, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )
    
    for (x, y, w, h) in faces:
        cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    #cv.imshow("Face Detection", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
