from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
CORS(app)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_uang.keras")

model = tf.keras.models.load_model(MODEL_PATH)

classes = [
    "asli_rp100000",
    "asli_rp50000",
    "bukan_uang",
    "palsu_rp100000",
    "palsu_rp50000"
]

@app.route("/")
def home():
    return "API Deteksi Uang Palsu Aktif"

@app.route("/predict", methods=["POST"])
def predict():
    print("=== REQUEST MASUK ===")

    file = request.files["image"]

    img = Image.open(file).convert("RGB")
    img = img.resize((224, 224))

    img = np.array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    print("Prediction:", prediction)
    print("Confidence:", confidence)

    if confidence < 80 :
     hasil = (
        "Tidak Terdeteksi. "
        "Aplikasi hanya mendeteksi uang "
        "Rp50.000 dan Rp100.000 emisi 2016–2022."
    )
    else:
      hasil = classes[class_index]

      if hasil == "bukan_uang":
        hasil = (
            "Objek yang terdeteksi bukan uang "
            "Rp50.000 atau Rp100.000 yang didukung aplikasi."
        )

    return jsonify({
        "kelas": hasil,
        "confidence": round(confidence, 2)
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )