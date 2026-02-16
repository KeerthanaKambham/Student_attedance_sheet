import cv2
from deepface import DeepFace
import pandas as pd
import datetime
import os
import time

# Get list of all registered students (folder names)
registered_students = os.listdir("dataset")

# Set to store detected students
present_students = set()

# Start webcam
cap = cv2.VideoCapture(0)

print("Scanning for 10 seconds...")

start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Scanning Attendance", frame)
    cv2.imwrite("temp.jpg", frame)

    try:
        result = DeepFace.find(
            img_path="temp.jpg",
            db_path="dataset/",
            enforce_detection=False,
            silent=True
        )

        if len(result[0]) > 0:
            identity = result[0]["identity"][0]
            name = os.path.basename(os.path.dirname(identity))
            present_students.add(name)

    except:
        pass

    # Stop after 10 seconds
    if time.time() - start_time > 10:
        break

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Create attendance file
now = datetime.datetime.now()
date = now.strftime("%Y-%m-%d")
time_now = now.strftime("%H:%M:%S")

attendance_data = []

for student in registered_students:
    if student in present_students:
        status = "Present"
    else:
        status = "Absent"

    attendance_data.append([student, status, date, time_now])

df = pd.DataFrame(attendance_data, columns=["Name", "Status", "Date", "Time"])
df.to_csv("attendance.csv", index=False)

print("\nFinal Attendance Result:")
for row in attendance_data:
    print(row[0], ":", row[1])
