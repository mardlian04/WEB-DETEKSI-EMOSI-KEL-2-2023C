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
    "MODEL_PATH", os.path.join(ROOT, "model", "facenet_emosi.tflite")
)
CLASSES_PATH = os.environ.get(
    "CLASSES_PATH", os.path.join(ROOT, "model", "labels.json")
)
PUBLIC_DIR = os.path.join(ROOT, "public")

IMG = 160  # fallback; ukuran aktual diambil dari input model TFLite
MAX_SIDE = 1024
OCC_WINDOW = 48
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
        input_details = self.interpreter.get_input_details()[0]
        self.input_index = input_details["index"]
        self.input_details = input_details
        input_shape = input_details["shape"]

        # Model klasifikasi gambar umumnya memakai format NHWC: [batch, height, width, channels].
        if len(input_shape) != 4:
            raise ValueError(
                f"Bentuk input model tidak didukung: {input_shape}. "
                "Model harus memiliki format [batch, height, width, channels]."
            )
        self.input_height = int(input_shape[1])
        self.input_width = int(input_shape[2])
        self.input_channels = int(input_shape[3])
        if self.input_channels not in (1, 3):
            raise ValueError(
                f"Jumlah channel input model tidak didukung: {self.input_channels}"
            )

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
        # Sesuaikan ukuran batch dengan dimensi yang diminta model.
        batch = np.asarray(batch)
        expected = (
            1,
            self.input_height,
            self.input_width,
            self.input_channels,
        )
        if batch.shape != expected:
            raise ValueError(
                f"Ukuran input prediksi {batch.shape} tidak sesuai "
                f"dengan ukuran model {expected}."
            )

        # Ikuti tipe data input model (float32 atau integer terkuantisasi).
        input_dtype = self.input_details["dtype"]
        if np.issubdtype(input_dtype, np.integer):
            scale, zero_point = self.input_details.get("quantization", (0.0, 0))
            if scale and scale > 0:
                batch = np.round(batch / scale + zero_point)
            limits = np.iinfo(input_dtype)
            batch = np.clip(batch, limits.min, limits.max).astype(input_dtype)
        else:
            batch = batch.astype(input_dtype)

        self.interpreter.set_tensor(self.input_index, batch)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_index)[0]

        # Dequantisasi output jika model menghasilkan integer terkuantisasi.
        output_details = self.interpreter.get_output_details()[0]
        if np.issubdtype(output_details["dtype"], np.integer):
            scale, zero_point = output_details.get("quantization", (0.0, 0))
            if scale and scale > 0:
                output = (output.astype(np.float32) - zero_point) * scale
        return output.astype(np.float32)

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
        face_resized = cv2.resize(
            face48,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_LINEAR,
        )

        if self.input_channels == 1:
            image = face_resized[..., np.newaxis]
        else:
            image = np.repeat(face_resized[..., np.newaxis], 3, axis=-1)

        # Model FER umumnya menerima piksel pada rentang 0-255.
        return image.astype(np.float32), box

    def predict_probs(self, face):
        p = self.run(face[None, ...])
        p_flip = self.run(face[:, ::-1, :][None, ...])
        return (p + p_flip) / 2

    def occlusion_map(self, face, class_idx, base_prob):
        height, width = face.shape[:2]
        window_h = min(OCC_WINDOW, height)
        window_w = min(OCC_WINDOW, width)
        y_edges = np.linspace(0, height - window_h, OCC_STEPS).astype(int)
        x_edges = np.linspace(0, width - window_w, OCC_STEPS).astype(int)
        fill = float(face.mean())
        heat = np.zeros((height, width), np.float32)
        count = np.zeros((height, width), np.float32)
        for y in y_edges:
            for x in x_edges:
                masked = face.copy()
                masked[y : y + window_h, x : x + window_w, :] = fill
                drop = max(
                    0.0, base_prob - float(self.run(masked[None, ...])[class_idx])
                )
                heat[y : y + window_h, x : x + window_w] += drop
                count[y : y + window_h, x : x + window_w] += 1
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
