"""
Bài 2 - ANN nhận dạng ảnh chữ viết số MNIST.
Hỗ trợ 2 cách:
1) Nếu có file giảng viên cung cấp: đặt tại data/mnist_train.csv và data/mnist_test.csv
   - cột đầu là label, 784 cột sau là pixel.
2) Nếu chưa có file, chương trình tự dùng keras.datasets.mnist.
Chạy: python bai_2_mnist_ann.py
Model lưu tại: models/mnist_ann.keras
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

LABELS = [f"Số {i}" for i in range(10)]


def read_mnist_csv(path):
    df = pd.read_csv(path, header=None)

    # Nếu dòng đầu là header chữ, bỏ dòng đó.
    try:
        pd.to_numeric(df.iloc[0, 0])
    except Exception:
        df = df.iloc[1:].reset_index(drop=True)

    df = df.apply(pd.to_numeric)
    y = df.iloc[:, 0].astype("int64").to_numpy()
    x = df.iloc[:, 1:].astype("float32").to_numpy().reshape(-1, 28, 28)
    x = x / 255.0
    return x, y


def load_data():
    train_csv = "data/mnist_train.csv"
    test_csv = "data/mnist_test.csv"

    if os.path.exists(train_csv) and os.path.exists(test_csv):
        print("Đang đọc MNIST từ file CSV do giảng viên cung cấp...")
        x_train, y_train = read_mnist_csv(train_csv)
        x_test, y_test = read_mnist_csv(test_csv)
    else:
        print("Không thấy file CSV, dùng MNIST có sẵn trong TensorFlow...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

    return x_train, y_train, x_test, y_test


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_history(history, output_path="outputs/mnist_history.png"):
    plt.figure()
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("MNIST ANN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    x_train, y_train, x_test, y_test = load_data()
    print("Train shape:", x_train.shape, y_train.shape)
    print("Test shape:", x_test.shape, y_test.shape)

    model = build_model()
    model.summary()

    history = model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=15,
        batch_size=128,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("models/mnist_ann.keras")
    plot_history(history)

    probs = model.predict(x_test[:10])
    preds = np.argmax(probs, axis=1)
    print("Dự đoán 10 ảnh đầu:")
    for i, pred in enumerate(preds):
        print(f"Ảnh {i}: dự đoán = {LABELS[pred]}, thực tế = {LABELS[y_test[i]]}")


if __name__ == "__main__":
    main()
