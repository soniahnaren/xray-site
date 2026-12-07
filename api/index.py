"""Flask API. Runs as a Vercel Python function and locally (`python api/index.py`).

Uploaded images are decoded and processed in memory only. They are never written
to disk and never logged.
"""
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from triage import InvalidImage, ModelNotLoaded, Triage  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # Vercel rejects bodies above ~4.5 MB anyway

_model = None
_model_error = None
try:
    _model = Triage(os.environ.get("TRIAGE_MODEL_DIR") or ROOT / "model")
except ModelNotLoaded as e:
    _model_error = str(e)
except Exception as e:  # corrupt onnx etc.
    _model_error = f"Model failed to load: {e.__class__.__name__}"


@app.after_request
def no_store(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/health")
def health():
    return jsonify(
        ok=True,
        model_loaded=_model is not None,
        labels=_model.labels if _model else [],
        model_version=_model.version if _model else None,
        detail=_model_error,
    )


@app.post("/api/predict")
def predict():
    if _model is None:
        return jsonify(error="model_not_loaded",
                       message="No trained model is installed on this server."), 503
    f = request.files.get("image")
    if f is None:
        return jsonify(error="no_image", message="Send the X-ray as a form field named 'image'."), 400
    try:
        return jsonify(_model.predict(f.read()))
    except InvalidImage as e:
        return jsonify(error="invalid_image", message=str(e)), 422
    except Exception:
        return jsonify(error="server_error", message="The server could not process this image."), 500


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="too_large", message="The image is larger than 4 MB."), 413


# Local development only: on Vercel the CDN serves /public.
@app.get("/")
def index():
    return send_from_directory(ROOT / "public", "index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
