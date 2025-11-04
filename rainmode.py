# rain_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# === 1️⃣ Create sample dataset ===
data = {
    "temperature": [30, 25, 28, 35, 32, 22, 24, 27, 26, 20, 21, 23, 29, 31, 19],
    "humidity":    [40, 80, 70, 30, 35, 85, 90, 75, 60, 95, 88, 84, 55, 50, 97],
    "pressure":    [1010, 1005, 1008, 1012, 1015, 1003, 1000, 1007, 1006, 998, 995, 1002, 1011, 1013, 990],
    "cloud":       [20, 90, 75, 10, 30, 95, 99, 80, 60, 100, 90, 92, 50, 40, 100],
    "rain":        [0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1],  # 1 = rain, 0 = no rain
}

df = pd.DataFrame(data)

# === 2️⃣ Split data ===
X = df[["temperature", "humidity", "pressure", "cloud"]]
y = df["rain"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === 3️⃣ Train model ===
model = RandomForestClassifier()
model.fit(X_train, y_train)

# === 4️⃣ Test model ===
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained successfully! Accuracy: {acc * 100:.2f}%")

# === 5️⃣ Save model to file ===
joblib.dump(model, "rain_model.pkl")
print("💾 Model saved as rain_model.pkl")
