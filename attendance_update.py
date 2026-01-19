import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from tensorflow.keras.models import load_model

# Load data & model
with open("face_data.pkl", "rb") as f:
    X, y, label_map = pickle.load(f)

model = load_model("face_model.h5")

# Predict
predictions = model.predict(X)
predicted_labels = np.argmax(predictions, axis=1)

recognized_students = set(label_map[label] for label in predicted_labels)

print("Recognized students:", recognized_students)

# Load attendance sheet
df = pd.read_excel("AI_csv.csv.xlsx")

today = datetime.now().strftime("%Y-%m-%d 00:00:00")

if today not in df.columns:
    df[today] = "A"

# Update attendance
for i in range(len(df)):
    if df.loc[i, "Student Name"] in recognized_students:
        df.loc[i, today] = "P"

df.to_excel("updated_attendance.xlsx", index=False)
print("✅ Attendance updated successfully")
