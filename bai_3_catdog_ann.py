"""
Bài 3 - ANN nhận dạng ảnh Cat hoặc Dog.
Chuẩn bị dữ liệu theo một trong hai cách:
Cách A:
    data/catdog/cat/*.jpg
    data/catdog/dog/*.jpg
Cách B:
    data/catdog/*.jpg, tên file có chữ cat hoặc dog.
Chạy: python bai_3_catdog_ann.py
Model lưu tại: models/catdog_ann.keras
"""
import os
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

DATA_DIR = "data/catdog"
IMG_SIZE = (64, 64)
CLASS_NAMES = ["cat", "dog"]

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


def is_image_file(path):
    return str(path).lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))


def load_catdog_dataset(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    images, labels = [], []

    # Cách A: có thư mục cat và dog
    cat_dir = data_dir / "cat"
    dog_dir = data_dir / "dog"
    if cat_dir.exists() and dog_dir.exists():
        folders = [(cat_dir, 0), (dog_dir, 1)]
        for folder, label in folders:
            for file in folder.rglob("*"):
                if is_image_file(file):
                    img = load_img(file, target_size=IMG_SIZE, color_mode="rgb")
                    arr = img_to_array(img).astype("float32") / 255.0
                    images.append(arr)
                    labels.append(label)
    else:
        # Cách B: tất cả ảnh nằm chung, tên file có cat/dog
        for file in data_dir.rglob("*"):
            if not is_image_file(file):
                continue
            name = file.name.lower()
            if "cat" in name:
                label = 0
            elif "dog" in name:
                label = 1
            else:
                continue
            img = load_img(file, target_size=IMG_SIZE, color_mode="rgb")
            arr = img_to_array(img).astype("float32") / 255.0
            images.append(arr)
            labels.append(label)

    if len(images) == 0:
        raise FileNotFoundError(
            "Chưa thấy ảnh Cat/Dog. Hãy đặt dữ liệu vào data/catdog/cat và data/catdog/dog "
            "hoặc đặt ảnh vào data/catdog với tên file có cat/dog."
        )

    x = np.array(images, dtype="float32")
    y = np.array(labels, dtype="int64")
    return x, y


def build_model(input_shape=(64, 64, 3)):
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_history(history, output_path="outputs/catdog_history.png"):
    plt.figure()
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Cat/Dog ANN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def predict_image(model, image_path):
    img = load_img(image_path, target_size=IMG_SIZE, color_mode="rgb")
    arr = img_to_array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    prob_dog = model.predict(arr, verbose=0)[0][0]
    pred = 1 if prob_dog >= 0.5 else 0
    return CLASS_NAMES[pred], float(prob_dog)


def main():
    x, y = load_catdog_dataset(DATA_DIR)
    print("Dataset shape:", x.shape, y.shape)
    print("Số ảnh cat:", np.sum(y == 0))
    print("Số ảnh dog:", np.sum(y == 1))

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(input_shape=x_train.shape[1:])
    model.summary()

    history = model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=20,
        batch_size=32,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("models/catdog_ann.keras")
    with open("models/catdog_labels.json", "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, ensure_ascii=False, indent=2)

    plot_history(history)

    probs = model.predict(x_test[:10])
    preds = (probs.reshape(-1) >= 0.5).astype(int)
    print("Dự đoán 10 ảnh đầu:")
    for i, pred in enumerate(preds):
        print(f"Ảnh {i}: dự đoán = {CLASS_NAMES[pred]}, thực tế = {CLASS_NAMES[y_test[i]]}")


if __name__ == "__main__":
    main()
