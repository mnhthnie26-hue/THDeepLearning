"""
Bài 6 - Flask triển khai dự đoán cho các câu 1-5.
Trước khi chạy Flask, hãy chạy các file bài 1-5 để tạo model trong thư mục models/.
Chạy:
    cd flask_app
    python app.py
Mở trình duyệt: http://127.0.0.1:5000
"""
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from flask import Flask, render_template, request
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = Path(__file__).resolve().parent / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

CIFAR10_LABELS = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
MNIST_LABELS = [f"Số {i}" for i in range(10)]
CATDOG_LABELS = ["cat", "dog"]


def safe_load_model(filename):
    path = MODEL_DIR / filename
    if path.exists():
        return keras.models.load_model(path)
    return None


# Load model nếu đã train.
cifar_model = safe_load_model("cifar10_ann.keras")
mnist_model = safe_load_model("mnist_ann.keras")
catdog_model = safe_load_model("catdog_ann.keras")
adult_model = safe_load_model("adult_ann.keras")
car_model = safe_load_model("car_ann.keras")

adult_pack = joblib.load(MODEL_DIR / "adult_preprocessor.joblib") if (MODEL_DIR / "adult_preprocessor.joblib").exists() else None
car_pack = joblib.load(MODEL_DIR / "car_preprocessor.joblib") if (MODEL_DIR / "car_preprocessor.joblib").exists() else None


def model_required(model, model_name):
    if model is None:
        return f"Chưa có {model_name}. Hãy chạy file train tương ứng trước."
    return None


def load_rgb_image(file_storage, size):
    img = Image.open(file_storage).convert("RGB").resize(size)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)


def load_grayscale_image(file_storage, size=(28, 28)):
    img = Image.open(file_storage).convert("L").resize(size)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)


@app.route("/")
def index():
    status = {
        "CIFAR10": cifar_model is not None,
        "MNIST": mnist_model is not None,
        "Cat/Dog": catdog_model is not None,
        "Adult": adult_model is not None and adult_pack is not None,
        "Car": car_model is not None and car_pack is not None,
    }
    return render_template("index.html", status=status)


@app.route("/predict_cifar", methods=["POST"])
def predict_cifar():
    err = model_required(cifar_model, "models/cifar10_ann.keras")
    if err:
        return render_template("result.html", title="CIFAR10", result=err)

    image_file = request.files.get("image")
    if not image_file:
        return render_template("result.html", title="CIFAR10", result="Bạn chưa chọn ảnh.")

    arr = load_rgb_image(image_file, (32, 32))
    probs = cifar_model.predict(arr, verbose=0)[0]
    pred = int(np.argmax(probs))
    result = f"Dự đoán: {CIFAR10_LABELS[pred]} - xác suất {probs[pred]:.4f}"
    return render_template("result.html", title="CIFAR10", result=result)


@app.route("/predict_mnist", methods=["POST"])
def predict_mnist():
    err = model_required(mnist_model, "models/mnist_ann.keras")
    if err:
        return render_template("result.html", title="MNIST", result=err)

    image_file = request.files.get("image")
    if not image_file:
        return render_template("result.html", title="MNIST", result="Bạn chưa chọn ảnh.")

    arr = load_grayscale_image(image_file, (28, 28))
    probs = mnist_model.predict(arr, verbose=0)[0]
    pred = int(np.argmax(probs))
    result = f"Dự đoán: {MNIST_LABELS[pred]} - xác suất {probs[pred]:.4f}"
    return render_template("result.html", title="MNIST", result=result)


@app.route("/predict_catdog", methods=["POST"])
def predict_catdog():
    err = model_required(catdog_model, "models/catdog_ann.keras")
    if err:
        return render_template("result.html", title="Cat/Dog", result=err)

    image_file = request.files.get("image")
    if not image_file:
        return render_template("result.html", title="Cat/Dog", result="Bạn chưa chọn ảnh.")

    arr = load_rgb_image(image_file, (64, 64))
    prob_dog = float(catdog_model.predict(arr, verbose=0)[0][0])
    pred = 1 if prob_dog >= 0.5 else 0
    confidence = prob_dog if pred == 1 else 1 - prob_dog
    result = f"Dự đoán: {CATDOG_LABELS[pred]} - độ tin cậy {confidence:.4f}"
    return render_template("result.html", title="Cat/Dog", result=result)


@app.route("/predict_adult", methods=["POST"])
def predict_adult():
    if adult_model is None or adult_pack is None:
        return render_template("result.html", title="Adult", result="Chưa có model/preprocessor Adult. Hãy chạy bai_4_adult_ann.py trước.")

    feature_columns = adult_pack["feature_columns"]
    numeric_cols = adult_pack["numeric_cols"]
    preprocessor = adult_pack["preprocessor"]

    data = {col: request.form.get(col, "") for col in feature_columns}
    df = pd.DataFrame([data])

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    Xp = preprocessor.transform(df)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()

    prob = float(adult_model.predict(Xp, verbose=0)[0][0])
    label = ">50K/năm" if prob >= 0.5 else "<=50K/năm"
    result = f"Dự đoán: {label} - xác suất >50K = {prob:.4f}"
    return render_template("result.html", title="Adult Income", result=result)


@app.route("/predict_car", methods=["POST"])
def predict_car():
    if car_model is None or car_pack is None:
        return render_template("result.html", title="Car", result="Chưa có model/preprocessor Car. Hãy chạy bai_5_car_ann.py trước.")

    feature_columns = car_pack["feature_columns"]
    preprocessor = car_pack["preprocessor"]
    label_encoder = car_pack["label_encoder"]

    data = {col: request.form.get(col, "") for col in feature_columns}
    df = pd.DataFrame([data])
    Xp = preprocessor.transform(df)
    if hasattr(Xp, "toarray"):
        Xp = Xp.toarray()

    probs = car_model.predict(Xp, verbose=0)[0]
    pred = int(np.argmax(probs))
    label = label_encoder.inverse_transform([pred])[0]
    result = f"Dự đoán: {label} - xác suất {probs[pred]:.4f}"
    return render_template("result.html", title="Car Evaluation", result=result)


if __name__ == "__main__":
    app.run(debug=True)
