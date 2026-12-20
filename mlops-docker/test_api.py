import requests

BASE = "http://localhost:8000"

sample = [
    13.2, 2.77, 2.51, 18.5, 103.0, 1.15, 2.61,
    0.26, 1.46, 3.0, 1.05, 3.33, 820.0
]

health = requests.get(f"{BASE}/health", timeout=5)
assert health.status_code == 200, "Health check failed"

resp = requests.post(
    f"{BASE}/predict",
    json={"features": sample},
    timeout=5
)
assert resp.status_code == 200, f"Predict failed: {resp.text}"
print("Prediction:", resp.json())

# Invalid input must be rejected with status 422
bad = requests.post(
    f"{BASE}/predict",
    json={"features": [1.0, 2.0]},
    timeout=5
)
assert bad.status_code == 422, "Validation test failed"

print("All tests passed")