import io
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from flask import Flask, jsonify, render_template, request, send_from_directory  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
STATIC_DATA = os.path.join(APP_DIR, "static", "data")
CKPT_PATH = os.environ.get("SARB_CKPT", os.path.join(ROOT, "checkpoints", "best.pth"))

from inference import Predictor  # noqa: E402

app = Flask(__name__, static_folder=os.path.join(APP_DIR, "static"), template_folder=os.path.join(APP_DIR, "templates"))
predictor = Predictor(CKPT_PATH) if os.path.exists(CKPT_PATH) else None
if predictor is not None:
    try:  # 预热模型，避免首次请求的冷启动耗时影响演示体验
        from PIL import Image as _Image
        predictor.predict(_Image.new("RGB", (224, 224)))
    except Exception:
        pass


def _load_static_json(name, default=None):
    path = os.path.join(STATIC_DATA, name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "model_loaded": predictor is not None,
        "model_meta": predictor.meta if predictor is not None else {},
        "device": str(predictor.device) if predictor is not None else "cpu",
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if predictor is None:
        return jsonify({"error": "模型权重未找到，请检查 checkpoints/best.pth"}), 503
    if "image" not in request.files:
        return jsonify({"error": "缺少上传图片字段 image"}), 400
    file = request.files["image"]
    try:
        threshold = float(request.form.get("threshold", 0.5))
    except ValueError:
        threshold = 0.5
    try:
        from PIL import Image
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "无法解析图片，请上传 JPG/PNG"}), 400
    result = predictor.predict(image, threshold=threshold)
    return jsonify(result)


@app.route("/api/results")
def results():
    data = _load_static_json("results.json", {"experiments": [], "curves": {}, "dataset": {}})
    return jsonify(data)


@app.route("/api/prototypes")
def prototypes():
    data = _load_static_json("prototypes_viz.json", {"classes": [], "stats": []})
    cls = request.args.get("cls")
    if cls is not None and cls in data.get("classes", []):
        idx = data["classes"].index(cls)
        return jsonify({"cls": cls, "viz": data["viz"][idx], "stat": data["stats"][idx]})
    return jsonify(data)


@app.route("/samples/<path:filename>")
def samples(filename):
    return send_from_directory(os.path.join(STATIC_DATA, "samples"), filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
