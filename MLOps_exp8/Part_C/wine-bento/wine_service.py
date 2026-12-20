from __future__ import annotations

from typing import List

import bentoml
import joblib

LABELS = ["class_0", "class_1", "class_2"]


@bentoml.service(
    resources={"cpu": "1"},
    traffic={"timeout": 30},
)
class WineClassifier:

    def __init__(self) -> None:
        self.model = joblib.load("model.pkl")

    @bentoml.api
    def predict(self, features: List[float]) -> str:
        if len(features) != 13:
            raise ValueError("Exactly 13 features are required")

        index = int(self.model.predict([features])[0])
        return LABELS[index]