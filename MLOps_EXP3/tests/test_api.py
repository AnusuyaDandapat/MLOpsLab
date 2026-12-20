import subprocess
import sys
import time
import json
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SERVER_URL = "http://127.0.0.1:9000"


def run_api_test():
    server = None

    try:
        print("Starting FastAPI server...")

        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.model_serving:app",
                "--host",
                "127.0.0.1",
                "--port",
                "9000"
            ],
            cwd=BASE_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        for attempt in range(20):
            try:
                with urllib.request.urlopen(
                    SERVER_URL, timeout=2
                ) as response:
                    if response.status == 200:
                        print("API server started successfully!")
                        break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("API server failed to start.")

        print("Testing prediction endpoint...")

        data = json.dumps({
            "features": [5.1, 3.5]
        }).encode("utf-8")

        request = urllib.request.Request(
            SERVER_URL + "/predict",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))

        assert result["status"] == "success"
        assert result["prediction"] in [0, 1, 2]

        print("API prediction test passed!")
        print("Prediction:", result["prediction"])
        print("Status:", result["status"])

    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=10)
            print("API server stopped.")


if __name__ == "__main__":
    run_api_test()