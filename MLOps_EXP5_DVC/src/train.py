import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train, y_train = train.drop(columns=["price"]), train["price"]
X_test, y_test = test.drop(columns=["price"]), test["price"]

model = SGDRegressor(random_state=42, max_iter=2000, tol=1e-3)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

metrics = {
    "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
    "r2": float(r2_score(y_test, predictions))
}

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Evaluation metrics:", metrics)

# Demonstration edit: DVC stage change detection.
