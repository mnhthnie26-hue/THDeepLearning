"""
Bài 5 - ANN dự báo đánh giá chất lượng xe ô tô từ bộ dữ liệu car.
Chuẩn bị: đặt file tại data/car.csv hoặc data/car.data.
- Nếu không có header, chương trình tự gán tên cột chuẩn Car Evaluation dataset.
- Nhãn là cột cuối: unacc, acc, good, vgood.
Chạy: python bai_5_car_ann.py
Model lưu tại: models/car_ann.keras
Preprocessor lưu tại: models/car_preprocessor.joblib
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

CAR_COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]


def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def find_data_path():
    for path in ["data/car.csv", "data/car.data", "car.csv", "car.data"]:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Không thấy data/car.csv hoặc data/car.data")


def load_car(path):
    df = pd.read_csv(path)

    # Nếu file không có header, pandas lấy dòng đầu làm header nên đọc lại.
    if df.shape[1] != 7 or not any(str(c).lower() in ["class", "label", "target"] for c in df.columns):
        df = pd.read_csv(path, header=None, names=CAR_COLUMNS)
    else:
        df.columns = [str(c).strip().lower().replace("-", "_") for c in df.columns]
        if df.columns[-1] != "class":
            df = df.rename(columns={df.columns[-1]: "class"})

    df = df.dropna().reset_index(drop=True)
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    label_col = df.columns[-1]
    X = df.drop(columns=[label_col])
    y_text = df[label_col]
    return X, y_text


def build_model(input_dim, num_classes):
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_history(history, output_path="outputs/car_history.png"):
    plt.figure()
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Car Evaluation ANN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    path = find_data_path()
    X, y_text = load_car(path)
    print("Dataset shape:", X.shape, y_text.shape)
    print("Các nhãn:", sorted(y_text.unique().tolist()))

    preprocessor = ColumnTransformer([
        ("cat", make_onehot_encoder(), X.columns.tolist())
    ])

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)
    if hasattr(X_train_p, "toarray"):
        X_train_p = X_train_p.toarray()
        X_test_p = X_test_p.toarray()

    model = build_model(input_dim=X_train_p.shape[1], num_classes=len(label_encoder.classes_))
    model.summary()

    history = model.fit(
        X_train_p, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=32,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test_p, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("models/car_ann.keras")
    joblib.dump({
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_columns": X.columns.tolist()
    }, "models/car_preprocessor.joblib")

    plot_history(history)

    probs = model.predict(X_test_p[:10])
    preds = np.argmax(probs, axis=1)
    print("Dự đoán 10 dòng đầu:")
    for i, pred in enumerate(preds):
        print(
            f"Dòng {i}: dự đoán = {label_encoder.inverse_transform([pred])[0]}, "
            f"thực tế = {label_encoder.inverse_transform([y_test[i]])[0]}"
        )


if __name__ == "__main__":
    main()
