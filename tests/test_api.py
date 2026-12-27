import cv2
import numpy as np
from fastapi.testclient import TestClient

from greengrader.app import app
from greengrader.synth import render_scene


def test_health_and_grade_roundtrip():
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["classifiers"]["rules"] is True
    page = client.get("/")
    assert page.status_code == 200
    assert "not an official" in page.text
    image = render_scene(4, n_beans=5)["image"]
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    response = client.post(
        "/api/grade",
        files={"file": ("tray.jpg", encoded.tobytes(), "image/jpeg")},
        data={"classifier": "rules", "process": "washed", "graded_sample": "false"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["classifier"] == "rules"
    assert body["n_beans"] >= 1
    assert body["indicative_screen"]["partial_defect_points"] is None
    assert "not an official" in body["report"].lower() or "not an official" in body["report"]
    bad = client.post(
        "/api/grade",
        files={"file": ("nope.txt", b"not-an-image", "text/plain")},
        data={"classifier": "rules"},
    )
    assert bad.status_code == 400


def test_empty_decode_uses_rules_on_blank():
    blank = np.full((80, 80, 3), 230, np.uint8)
    ok, encoded = cv2.imencode(".png", blank)
    assert ok
    client = TestClient(app)
    response = client.post(
        "/api/grade",
        files={"file": ("blank.png", encoded.tobytes(), "image/png")},
        data={"classifier": "rules", "graded_sample": "false"},
    )
    assert response.status_code == 200
    assert response.json()["n_beans"] == 0
