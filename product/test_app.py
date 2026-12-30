import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app
import database
import inspector

def picture(size=(300, 400), format="PNG"):
    file = io.BytesIO()
    Image.new("RGB", size, "green").save(file, format)
    return file.getvalue()

def fake_inspection(image):
    # Tests of the API do not need the real models
    result = {"model_version": "test", "score": 0.21, "refer_low": 0.2, "refer_high": 0.22,
              "light": 0.5, "model_decision": "REFER", "decision": "REFER", "light_problem": None, "area_marked": False, "processing_ms": 1.0}
    return result, image

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(database, "DATABASE_FILE", str(tmp_path / "test.db"))
    monkeypatch.setattr(app, "IMAGES_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(inspector, "inspect_board", fake_inspection)
    database.create_table()
    return TestClient(app.app)

def send(client, content, name="board.png"):
    return client.post("/inspect", files={"file": (name, content)})

def test_inspection_is_saved(client):
    row = send(client, picture()).json()
    assert row["decision"] == "REFER"
    assert row["human_decision"] is None
    assert client.get("/inspections").json() == [row]
    assert client.get(f"/inspections/{row['id']}/overlay").status_code == 200

@pytest.mark.parametrize("content, status", [
    (b"not an image", 422),
    (b"", 422),
    (picture()[:200], 422),
    (picture(format="GIF"), 422),
    (picture(size=(100, 100)), 422),
    (picture(size=(6000, 5000)), 413),
    (b"0" * (10 * 1024 * 1024 + 1), 413),
])
def test_bad_files_are_rejected(client, content, status):
    assert send(client, content).status_code == status
    assert client.get("/inspections").json() == []

def test_review_is_saved_once(client):
    row = send(client, picture()).json()
    url = f"/inspections/{row['id']}/review"
    body = {"human_decision": "FAIL", "reviewer": "Mohamed", "comment": "Bent pin"}
    reviewed = client.post(url, json=body).json()
    assert (reviewed["decision"], reviewed["human_decision"]) == ("REFER", "FAIL")
    assert client.post(url, json=body).status_code == 409
    assert client.post(url, json={**body, "human_decision": "MAYBE"}).status_code == 422

def test_report_is_safe(client):
    row = send(client, picture(), name="<script>.png").json()
    report = client.get(f"/inspections/{row['id']}/report")
    assert "attachment" in report.headers["content-disposition"]
    assert "<script>" not in report.text

def test_unknown_inspection(client):
    for path in ["", "/overlay", "/report"]:
        assert client.get(f"/inspections/unknown{path}").status_code == 404

@pytest.mark.parametrize("light, problem", [
    (0.459, "The photo is too dark"),
    (0.46, None),
    (0.57, None),
    (0.571, "The photo is too bright"),
])
def test_light_check(light, problem):
    assert inspector.check_light(light) == problem

# The real models
needs_models = pytest.mark.skipif(
    not all(os.path.exists(os.path.join(folder, "model.pt")) for folder in (inspector.DETECTOR_DIR, inspector.UNET_DIR)),
    reason="run get_models.py first",
)

@needs_models
def test_real_models_repeat_the_same_result():
    inspector.load_models()
    image = Image.effect_noise((500, 400), 60).convert("RGB")
    first, overlay = inspector.inspect_board(image)
    second, _ = inspector.inspect_board(image)
    assert first["score"] == second["score"]
    assert 0 <= first["score"] <= 1
    assert overlay.size == image.size

    dark, _ = inspector.inspect_board(Image.new("RGB", (500, 400), "black"))
    assert (dark["decision"], dark["light_problem"]) == ("REFER", "The photo is too dark")
