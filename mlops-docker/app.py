# Wine classification API
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load the trained model
with open("model.json", "r") as file:
    model = json.load(file)

centroids = model["centroids"]
classes = model["classes"]

app = FastAPI()


class WineData(BaseModel):
    features: list[float]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: WineData):

    if len(data.features) != 13:
        raise HTTPException(
            status_code=422,
            detail="Exactly 13 numerical features are required."
        )

    # Calculate distance from each class centroid
    distances = {}

    for label, centroid in centroids.items():
        distance = sum(
            (data.features[i] - centroid[i]) ** 2
            for i in range(13)
        )
        distances[label] = distance

    # Select the nearest centroid
    predicted_class = min(distances, key=distances.get)

    return {"prediction": classes[int(predicted_class)]}