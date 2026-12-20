from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Load Wine dataset
wine = load_wine()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.2, random_state=42
)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model accuracy: {acc:.4f}")

# Save trained model
joblib.dump(model, "model.pkl")
print("Model saved successfully as model.pkl")