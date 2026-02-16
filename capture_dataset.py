import cv2
import os

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

name = input("Enter student name: ")
path = f"dataset/{name}"

if not os.path.exists(path):
    os.makedirs(path)

cap = cv2.VideoCapture(0)
count = 0

print("Press 's' to capture image")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        if cv2.waitKey(1) & 0xFF == ord('s'):
            cv2.imwrite(f"{path}/{count}.jpg", face)
            count += 1
            print("Saved image:", count)

    cv2.imshow("Capture Dataset", frame)

    if count >= 30:
        break

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
