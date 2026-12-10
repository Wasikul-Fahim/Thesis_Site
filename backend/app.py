"""Minimal backend: Flask serves the static page and a small JSON API."""
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, request, send_from_directory  # noqa: E402

from config import constants as C  # noqa: E402
from fallcore import io_validate, pipeline  # noqa: E402

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = C.MAX_BYTES + 1024
JOBS = OrderedDict()  # job_id -> (result, state); keep the last few only


@app.post("/api/analyze")
def analyze():
    f = request.files.get("file")
    if f is None:
        return jsonify(error={"code": "E008", "message": "No file uploaded."}), 400
    try:
        result, state = pipeline.analyze(f.read(), f.filename or "upload.txt")
    except io_validate.ValidationError as e:
        return jsonify(error={"code": e.code, "message": e.message}), 422
    JOBS[result["job_id"]] = (result, state)
    while len(JOBS) > 5:
        JOBS.popitem(last=False)
    return jsonify(result)


@app.get("/api/window/<job_id>/<int:index>")
def window(job_id, index):
    job = JOBS.get(job_id)
    if job is None or not 0 <= index < len(job[1]["segs"]):
        return jsonify(error={"code": "E404", "message": "Unknown job or window."}), 404
    return jsonify(pipeline.window_assets(job[1], index))


@app.get("/api/health")
def health():
    return jsonify(status="ok", models="ready" if pipeline.models_available() else "missing")


@app.errorhandler(413)
def too_big(_):
    return jsonify(error={"code": "E009", "message": "File is too large."}), 413


@app.get("/")
def index():
    return send_from_directory(ROOT / "web", "index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
