import base64
import json
import os

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.environ.get(
    "MODEL_PATH", os.path.join(ROOT, "model", "facenet_fer2013.tflite")
)
CLASSES_PATH = os.environ.get(
    "CLASSES_PATH", os.path.join(ROOT, "model", "labels.json")
)
PUBLIC_DIR = os.path.join(ROOT, "public")

IMG = 160
MAX_SIDE = 1024
OCC_WINDOW = 60
OCC_STEPS = 4
DEFAULT_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
LABEL_ID = {
    "angry": "Marah",
    "disgust": "Jijik",
    "fear": "Takut",
    "happy": "Senang",
    "neutral": "Netral",
    "sad": "Sedih",
    "surprise": "Terkejut",
}


def load_class_names():
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASSES


class EmotionEngine:
    def __init__(self, interpreter, class_names):
        self.class_names = class_names
        self.interpreter = interpreter
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        self.output_index = self.interpreter.get_output_details()[0]["index"]
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.face_cascade = None if cascade.empty() else cascade

    @classmethod
    def from_path(cls, model_path, class_names):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")
        return cls(Interpreter(model_path=model_path, num_threads=2), class_names)

    def run(self, batch):
        x = batch.astype(np.float32) / 127.5 - 1.0
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        self.interpreter.set_tensor(self.input_index, x)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_index)[0]

    def detect_face(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.face_cascade is None:
            return gray, None
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) == 0:
            return gray, None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return gray[y : y + h, x : x + w], (int(x), int(y), int(w), int(h))

    def prepare(self, bgr):
        crop, box = self.detect_face(bgr)
        face48 = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
        face_in = cv2.resize(face48, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        rgb = np.stack([face_in] * 3, axis=-1).astype(np.float32)
        return rgb, box

    def predict_probs(self, face):
        p = self.run(face[None, ...])
        p_flip = self.run(face[:, ::-1, :][None, ...])
        return (p + p_flip) / 2

    def occlusion_map(self, face, class_idx, base_prob):
        edges = np.linspace(0, IMG - OCC_WINDOW, OCC_STEPS).astype(int)
        fill = float(face.mean())
        heat = np.zeros((IMG, IMG), np.float32)
        count = np.zeros((IMG, IMG), np.float32)
        for y in edges:
            for x in edges:
                masked = face.copy()
                masked[y : y + OCC_WINDOW, x : x + OCC_WINDOW, :] = fill
                drop = max(
                    0.0, base_prob - float(self.run(masked[None, ...])[class_idx])
                )
                heat[y : y + OCC_WINDOW, x : x + OCC_WINDOW] += drop
                count[y : y + OCC_WINDOW, x : x + OCC_WINDOW] += 1
        heat = heat / np.maximum(count, 1)
        heat = cv2.GaussianBlur(heat, (0, 0), 6)
        return heat / (heat.max() + 1e-8)

    def analyze(self, bgr, explain=True):
        face, box = self.prepare(bgr)
        probs = self.predict_probs(face)
        idx = int(np.argmax(probs))
        heat = (
            self.occlusion_map(face, idx, float(self.run(face[None, ...])[idx]))
            if explain
            else None
        )
        return face, box, heat, probs, idx


def overlay(face_rgb, heat, alpha=0.45):
    base = np.uint8(face_rgb)
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8((1 - alpha) * base + alpha * colored)


def to_data_url(rgb):
    ok, buf = cv2.imencode(
        ".jpg", np.uint8(rgb)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def decode_image(file_bytes):
    bgr = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        bgr = cv2.resize(
            bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    return bgr


def create_app(engine=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
    app.engine = engine

    def get_engine():
        if app.engine is None:
            app.engine = EmotionEngine.from_path(MODEL_PATH, load_class_names())
        return app.engine

    @app.get("/")
    def index():
        return send_from_directory(PUBLIC_DIR, "index.html")

    @app.get("/<path:name>")
    def assets(name):
        if name.startswith("api/"):
            return jsonify(error="Tidak ditemukan."), 404
        return send_from_directory(PUBLIC_DIR, name)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", classes=get_engine().class_names)

    @app.post("/api/predict")
    def predict():
        file = request.files.get("image")
        if file is None:
            return jsonify(error="Tidak ada gambar yang dikirim."), 400
        bgr = decode_image(file.read())
        if bgr is None:
            return jsonify(error="Gambar tidak bisa dibaca."), 400

        explain = request.form.get("explain", "1") == "1"
        engine = get_engine()
        face, box, heat, probs, idx = engine.analyze(bgr, explain=explain)

        annotated = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (34, 197, 94),
                max(2, annotated.shape[1] // 200),
            )

        names = engine.class_names
        return jsonify(
            label=names[idx],
            label_id=LABEL_ID.get(names[idx], names[idx]),
            confidence=float(probs[idx]),
            face_detected=box is not None,
            probabilities=[
                {"label": n, "label_id": LABEL_ID.get(n, n), "value": float(p)}
                for n, p in zip(names, probs)
            ],
            input_image=to_data_url(annotated),
            face_image=to_data_url(face),
            explain_image=(
                to_data_url(overlay(face, heat)) if heat is not None else None
            ),
        )

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Ukuran gambar terlalu besar."), 413

    @app.errorhandler(FileNotFoundError)
    def missing_model(err):
        return jsonify(error=str(err)), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
