import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load data
with open("face_data.pkl", "rb") as f:
    X, y, label_map = pickle.load(f)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Neural Network Model
model = Sequential([
    Dense(64, activation='relu', input_shape=(128,)),
    Dense(32, activation='relu'),
    Dense(len(label_map), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

model.save("face_model.h5")
print("✅ Model trained & saved")
