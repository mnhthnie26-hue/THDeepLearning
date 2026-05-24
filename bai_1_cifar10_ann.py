"""
Bài 1 - ANN nhận dạng ảnh CIFAR10 có sẵn trong TensorFlow.
Chạy: python bai_1_cifar10_ann.py
Model lưu tại: models/cifar10_ann.keras
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

LABELS = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


def plot_history(history, output_path="outputs/cifar10_history.png"):
    plt.figure()
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("CIFAR10 ANN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)

    print("Train shape:", x_train.shape, y_train.shape)
    print("Test shape:", x_test.shape, y_test.shape)

    model = build_model()
    model.summary()

    history = model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=20,
        batch_size=128,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("models/cifar10_ann.keras")
    plot_history(history)

    # Dự đoán thử 10 ảnh đầu tiên
    probs = model.predict(x_test[:10])
    preds = np.argmax(probs, axis=1)
    print("Dự đoán 10 ảnh đầu:")
    for i, pred in enumerate(preds):
        print(f"Ảnh {i}: dự đoán = {LABELS[pred]}, thực tế = {LABELS[y_test[i]]}")


if __name__ == "__main__":
    main()
