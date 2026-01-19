import numpy as np
import pandas as pd
import pickle

print("🔹 Loading attendance file...")
df = pd.read_excel("AI_csv.csv.xlsx")

students = df["Student Name"].unique()
num_students = len(students)

print("🔹 Students found:", students)

# Simulated face embeddings (like FaceNet output)
np.random.seed(42)
X = np.random.rand(num_students * 5, 128)
y = np.repeat(range(num_students), 5)

label_map = {i: students[i] for i in range(num_students)}

with open("face_data.pkl", "wb") as f:
    pickle.dump((X, y, label_map), f)


print("✅ face_data.pkl CREATED SUCCESSFULLY")
