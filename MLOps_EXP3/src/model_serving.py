import os
import pickle
from fastapi import FastAPI
from pydantic import BaseModel, Field
import uvicorn

app = FastAPI(
    title="Decision Tree ML Model API",
    description="API for serving the trained Decision Tree classifier",
    version="1.0"
)

# Locate the saved model relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "decision_tree.pkl")

# Load trained Decision Tree
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


# Prediction logic matching train.py
def predict(tree, features):
    if not isinstance(tree, dict):
        return tree

    if features[tree["index"]] <= tree["value"]:
        return predict(tree["left"], features)

    return predict(tree["right"], features)


# Define API input
class PredictionInput(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=2,
        max_length=2
    )


@app.get("/")
def home():
    return {
        "message": "Decision Tree Model API is running!"
    }


@app.post("/predict")
def predict_endpoint(data: PredictionInput):
    result = predict(model, data.features)

    return {
        "prediction": int(result),
        "status": "success"
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9000)