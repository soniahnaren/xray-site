"""OpenCV pipeline for chest X-ray triage.

One module is shared by the web API and by the training scripts, so the image
is prepared in exactly the same way when the model learns and when it predicts.

Steps: decode -> validate -> CLAHE -> resize/normalise -> cv2.dnn forward
       -> class probabilities + class activation map -> JET overlay.
"""
from __future__ import annotations

import base64
import json
import threading
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DISPLAY_MAX = 768          # longest side of the images sent back to the browser
LOW_CONFIDENCE = 0.60      # below this the tool says "ask a human"
EDGE_MARGIN = 0.09         # CAM peak in the outermost cell of the 7x7 grid (centre at ~0.07)


class InvalidImage(ValueError):
    """The upload cannot be used as a chest X-ray (message is shown to the user)."""


# --------------------------------------------------------------------------- #
# Image preparation (shared with training)
# --------------------------------------------------------------------------- #
def decode_gray(data: bytes) -> np.ndarray:
    """Bytes of a PNG/JPEG/BMP/TIFF -> uint8 grayscale image.

    Raises InvalidImage for undecodable files, tiny images, colour photos and
    near-uniform images. Handles 16-bit scans and alpha channels.
    """
    if not data:
        raise InvalidImage("The file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise InvalidImage("This file could not be read as an image. Use PNG or JPG.")

    if img.dtype != np.uint8:  # 16-bit radiographs
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim == 3 and img.shape[2] == 3:
        # Radiographs saved as RGB have (almost) no colour. Photos and screenshots do.
        spread = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
        if float((spread > 30).mean()) > 0.02:
            raise InvalidImage("This looks like a colour photo or screenshot, not a chest X-ray.")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 3:
        img = img[:, :, 0]

    h, w = img.shape
    if min(h, w) < 128:
        raise InvalidImage("The image is too small (minimum 128 pixels on the short side).")
    if float(img.std()) < 12:
        raise InvalidImage("The image is almost uniform, so it cannot be a usable X-ray.")
    ratio = max(h, w) / min(h, w)
    if ratio > 2.0:
        raise InvalidImage("The image shape is unusual for a chest X-ray. Crop it to the chest.")
    return img


def enhance(gray: np.ndarray) -> np.ndarray:
    """CLAHE contrast enhancement (same settings for training and serving)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def prepare(gray: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """uint8 gray -> uint8 (size, size): CLAHE + resize. Training caches this form."""
    return cv2.resize(enhance(gray), (size, size), interpolation=cv2.INTER_AREA)


def normalize(small: np.ndarray) -> np.ndarray:
    """uint8 (H, W) -> float32 CHW with the 3 channels and ImageNet statistics the model expects."""
    rgb = np.repeat(small[:, :, None], 3, axis=2).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def preprocess(gray: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """uint8 gray -> float32 CHW array, exactly what the model sees at serving time."""
    return normalize(prepare(gray, size))


def load_prepared(path: str | Path, size: int = IMG_SIZE) -> np.ndarray:
    """Used by training scripts: file path -> uint8 (size, size) after validation + CLAHE."""
    return prepare(decode_gray(Path(path).read_bytes()), size)


# --------------------------------------------------------------------------- #
# Heat map helpers
# --------------------------------------------------------------------------- #
def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _jpeg_b64(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _display_size(h: int, w: int) -> tuple[int, int]:
    s = DISPLAY_MAX / max(h, w)
    s = min(s, 1.0)
    return max(1, round(w * s)), max(1, round(h * s))


def overlay_heatmap(base_gray: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Blend a 0..1 CAM onto a grayscale image using cv2.applyColorMap(JET)."""
    h, w = base_gray.shape
    cam_full = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_full = np.clip(cam_full, 0.0, 1.0)
    heat = cv2.applyColorMap((cam_full * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    alpha = (np.clip((cam_full - 0.25) / 0.75, 0, 1) * 0.65)[:, :, None]
    out = base * (1 - alpha) + heat.astype(np.float32) * alpha
    return out.astype(np.uint8)


def describe_focus(cam: np.ndarray) -> dict:
    """Plain-language summary of where the CAM is strongest."""
    h, w = cam.shape
    mask = cam >= 0.5
    area = float(mask.mean())
    py, px = np.unravel_index(int(cam.argmax()), cam.shape)
    peak = (px + 0.5) / w, (py + 0.5) / h
    on_edge = bool(
        peak[0] < EDGE_MARGIN or peak[0] > 1 - EDGE_MARGIN
        or peak[1] < EDGE_MARGIN or peak[1] > 1 - EDGE_MARGIN
    )
    ys, xs = np.nonzero(mask)
    weights = cam[ys, xs]
    cx = float((xs + 0.5).dot(weights) / weights.sum() / w)
    cy = float((ys + 0.5).dot(weights) / weights.sum() / h)
    left_share = float(mask[:, : w // 2].sum() / max(mask.sum(), 1))
    # Radiographs are shown as if facing the patient: image-left is the patient's RIGHT.
    if min(left_share, 1 - left_share) > 0.30:
        side = "both lungs"
    else:
        side = "right lung" if left_share > 0.5 else "left lung"
    zone = "upper" if cy < 0.38 else ("middle" if cy < 0.62 else "lower")
    region = side if side == "both lungs" else f"{zone} {side}"
    return {"region": region, "diffuse": bool(area > 0.45), "on_edge": on_edge, "centroid": [cx, cy], "area": area}


def _priority(p_abnormal: float, low_conf: bool) -> str:
    level = 2 if p_abnormal >= 0.70 else (1 if p_abnormal >= 0.40 else 0)
    if low_conf:
        level = max(level, 1)  # an unsure scan is never "routine"
    return ["Routine", "Medium", "High"][level]


# --------------------------------------------------------------------------- #
# Model wrapper
# --------------------------------------------------------------------------- #
class ModelNotLoaded(RuntimeError):
    pass


class Triage:
    """Loads model/model.onnx with cv2.dnn and produces a full triage result."""

    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        onnx_path, meta_path, w_path = d / "model.onnx", d / "labels.json", d / "cam_weights.npy"
        missing = [p.name for p in (onnx_path, meta_path, w_path) if not p.exists()]
        if missing:
            raise ModelNotLoaded("Missing model files: " + ", ".join(missing))
        meta = json.loads(meta_path.read_text())
        self.labels: list[str] = meta["labels"]
        self.temperature: float = float(meta.get("temperature", 1.0))
        self.size: int = int(meta.get("img_size", IMG_SIZE))
        self.version: str = str(meta.get("version", "unversioned"))
        self.cam_w = np.load(w_path).astype(np.float32)  # (classes, channels)
        if self.cam_w.shape[0] != len(self.labels):
            raise ModelNotLoaded("cam_weights.npy does not match labels.json")
        self.normal_idx = next((i for i, n in enumerate(self.labels) if n.lower() == "normal"), None)
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        self._lock = threading.Lock()  # cv2.dnn nets are not thread safe

    # ---- inference ----
    def _forward(self, chw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        blob = chw[None, ...].astype(np.float32)
        with self._lock:
            self.net.setInput(blob)
            logits, feats = self.net.forward(["logits", "features"])
        return logits.reshape(-1), feats[0]

    def predict(self, data: bytes) -> dict:
        gray = decode_gray(data)
        logits, feats = self._forward(preprocess(gray, self.size))
        probs = _softmax(logits / self.temperature)
        top = int(probs.argmax())
        conf = float(probs[top])
        low_conf = conf < LOW_CONFIDENCE
        label = self.labels[top]
        is_normal = self.normal_idx is not None and top == self.normal_idx

        cam = np.maximum(np.tensordot(self.cam_w[top], feats, axes=(0, 0)), 0)
        cam = cam / cam.max() if cam.max() > 1e-8 else cam
        focus = describe_focus(cam)

        p_abn = 1.0 - float(probs[self.normal_idx]) if self.normal_idx is not None else conf
        warnings = []
        if low_conf:
            warnings.append("Low confidence. Ask a human to review this scan.")
        if focus["on_edge"] and not is_normal:
            warnings.append("The strongest focus is at the edge of the image. Check for text, markers or "
                            "borders before trusting this result.")

        if is_normal:
            note = ("The model did not find a pattern to flag. The heat map shows where it looked "
                    "when deciding the scan is normal.")
        elif focus["diffuse"]:
            note = "The heat map is spread widely across the image, so no single region stands out."
        else:
            note = f"The heat map shows the model focused on the {focus['region']}, consistent with the prediction."

        dw, dh = _display_size(*gray.shape)
        base = cv2.resize(enhance(gray), (dw, dh), interpolation=cv2.INTER_AREA)
        return {
            "label": label,
            "is_normal": bool(is_normal),
            "confidence": round(conf * 100, 1),
            "low_confidence": low_conf,
            "probabilities": {n: round(float(p) * 100, 1) for n, p in zip(self.labels, probs)},
            "abnormal_probability": round(p_abn * 100, 1),
            "priority": _priority(p_abn, low_conf),
            "note": note,
            "warnings": warnings,
            "focus": {"region": focus["region"], "diffuse": focus["diffuse"], "on_edge": focus["on_edge"]},
            "image_jpeg_b64": _jpeg_b64(base),
            "overlay_jpeg_b64": _jpeg_b64(overlay_heatmap(base, cam)),
            "model_version": self.version,
        }
