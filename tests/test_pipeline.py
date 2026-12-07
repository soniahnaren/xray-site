import base64
import importlib
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from make_test_model import build  # noqa: E402
from triage import InvalidImage, ModelNotLoaded, Triage, decode_gray  # noqa: E402
from triage.pipeline import describe_focus, _priority  # noqa: E402


def png(arr):
    return cv2.imencode(".png", arr)[1].tobytes()


def fake_xray(h=640, w=520, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 30, np.uint8)
    cv2.ellipse(img, (w // 3, h // 2), (90, 150), 0, 0, 360, 110, -1)
    cv2.ellipse(img, (2 * w // 3, h // 2), (90, 150), 0, 0, 360, 110, -1)
    cv2.rectangle(img, (w // 2 - 12, h // 4), (w // 2 + 12, 3 * h // 4), 170, -1)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    return np.clip(img.astype(int) + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    build(d)
    return d


def test_decode_rejects_bad_inputs():
    with pytest.raises(InvalidImage):
        decode_gray(b"")
    with pytest.raises(InvalidImage):
        decode_gray(b"not an image")
    with pytest.raises(InvalidImage):
        decode_gray(png(np.zeros((64, 64), np.uint8)))                    # too small
    with pytest.raises(InvalidImage):
        decode_gray(png(np.full((300, 300), 100, np.uint8)))              # uniform
    colour = np.zeros((300, 300, 3), np.uint8); colour[:, :, 2] = 220; colour[:150] = (200, 30, 30)
    with pytest.raises(InvalidImage):
        decode_gray(png(colour))                                          # colour photo
    shot = cv2.cvtColor(fake_xray(), cv2.COLOR_GRAY2BGR)
    shot[100:260, 100:260] = (40, 60, 220)                                # small coloured UI element
    with pytest.raises(InvalidImage):
        decode_gray(png(shot))                                            # screenshot
    with pytest.raises(InvalidImage):
        decode_gray(png(fake_xray(h=900, w=300)))                         # odd aspect ratio


def test_decode_accepts_gray_rgb_and_16bit():
    g = fake_xray()
    assert decode_gray(png(g)).shape == g.shape
    assert decode_gray(png(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))).ndim == 2
    g16 = (g.astype(np.uint16) * 256)
    assert decode_gray(png(g16)).dtype == np.uint8


def test_missing_model_files(tmp_path):
    with pytest.raises(ModelNotLoaded):
        Triage(tmp_path)


def test_predict_schema(model_dir):
    r = Triage(model_dir).predict(png(fake_xray()))
    assert set(r["probabilities"]) == {"normal", "pneumonia", "tb", "covid"}
    assert abs(sum(r["probabilities"].values()) - 100) < 0.5
    assert r["priority"] in {"Routine", "Medium", "High"}
    assert 0 <= r["confidence"] <= 100
    for key in ("image_jpeg_b64", "overlay_jpeg_b64"):
        im = cv2.imdecode(np.frombuffer(base64.b64decode(r[key]), np.uint8), cv2.IMREAD_COLOR)
        assert im is not None and max(im.shape[:2]) <= 768
    assert r["image_jpeg_b64"] != r["overlay_jpeg_b64"]


def test_deterministic(model_dir):
    t = Triage(model_dir)
    a, b = t.predict(png(fake_xray())), t.predict(png(fake_xray()))
    assert a["probabilities"] == b["probabilities"]


def test_focus_description():
    cam = np.zeros((7, 7), np.float32); cam[5, 1] = 1.0; cam[5, 2] = 0.8   # lower, image-left
    f = describe_focus(cam)
    assert f["region"] == "lower right lung"          # image-left = patient's right
    cam = np.zeros((7, 7), np.float32); cam[0, 3] = 1.0
    assert describe_focus(cam)["on_edge"]
    cam = np.zeros((7, 7), np.float32); cam[3, 1] = 1.0; cam[3, 5] = 1.0
    assert describe_focus(cam)["region"] == "both lungs"


def test_priority_rules():
    assert _priority(0.9, False) == "High"
    assert _priority(0.5, False) == "Medium"
    assert _priority(0.1, False) == "Routine"
    assert _priority(0.1, True) == "Medium"   # unsure is never routine


def test_api(model_dir, monkeypatch):
    monkeypatch.setenv("TRIAGE_MODEL_DIR", str(model_dir))
    sys.modules.pop("api.index", None)
    spec = importlib.util.spec_from_file_location("api_index", ROOT / "api" / "index.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    c = mod.app.test_client()
    h = c.get("/api/health").get_json()
    assert h["model_loaded"] and h["labels"][0] == "normal"
    ok = c.post("/api/predict", data={"image": (io.BytesIO(png(fake_xray())), "a.png")})
    assert ok.status_code == 200 and "overlay_jpeg_b64" in ok.get_json()
    assert ok.headers["Cache-Control"] == "no-store"
    assert c.post("/api/predict", data={}).status_code == 400
    bad = c.post("/api/predict", data={"image": (io.BytesIO(b"junk"), "a.png")})
    assert bad.status_code == 422 and "message" in bad.get_json()
    big = c.post("/api/predict", data={"image": (io.BytesIO(b"0" * (5 * 1024 * 1024)), "a.png")})
    assert big.status_code == 413


def test_api_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGE_MODEL_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("api_index2", ROOT / "api" / "index.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    c = mod.app.test_client()
    assert c.get("/api/health").get_json()["model_loaded"] is False
    r = c.post("/api/predict", data={"image": (io.BytesIO(png(fake_xray())), "a.png")})
    assert r.status_code == 503 and r.get_json()["error"] == "model_not_loaded"
