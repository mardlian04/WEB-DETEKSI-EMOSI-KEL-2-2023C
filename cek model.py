import os

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(ROOT, "model", "facenet_fer2013.tflite")

print("Lokasi model:", MODEL_PATH)
print("File ditemukan:", os.path.exists(MODEL_PATH))

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

print("\n=== INFORMASI MODEL ===")

print("\nINPUT MODEL:")
for item in interpreter.get_input_details():
    print("Shape:", item["shape"])
    print("Shape Signature:", item["shape_signature"])
    print("Data Type:", item["dtype"])
    print("Tensor Name:", item["name"])

print("\nOUTPUT MODEL:")
for item in interpreter.get_output_details():
    print("Shape:", item["shape"])
    print("Data Type:", item["dtype"])
    print("Tensor Name:", item["name"])
