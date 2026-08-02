import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("dataset/flood_risk_dataset.csv")

print("Dataset Shape:", df.shape)

# ==========================
# Select Features
# ==========================

features = [
    "rainfall",
    "avg_temp",
    "wind_speed",
    "air_pressure",
    "humidity",
    "latitude",
    "longitude"
]

X = df[features]
y = df["Flood_Risk_Level"]

# ==========================
# Encode Target Labels
# ==========================

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("\nClasses:")
print(label_encoder.classes_)

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================
# Train Model
# ==========================

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Started...")

model.fit(X_train, y_train)

print("Training Completed!")

# ==========================
# Evaluation
# ==========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)

print("\nConfusion Matrix:\n")

print(confusion_matrix(y_test, y_pred))

# ==========================
# Feature Importance
# ==========================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:\n")
print(importance)

# ==========================
# Save Model
# ==========================

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/flood_model.pkl"
)

joblib.dump(
    label_encoder,
    "model/label_encoder.pkl"
)

joblib.dump(
    features,
    "model/features.pkl"
)

print("\nModel files saved successfully.")