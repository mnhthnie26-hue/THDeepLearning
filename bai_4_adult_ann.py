"""
Bài 4 - ANN dự báo thu nhập >50K/năm hay <=50K/năm từ bộ dữ liệu adult.
Chuẩn bị: đặt file tại data/adult.csv hoặc data/adult.data.
- Nếu không có header, chương trình tự gán tên cột chuẩn Adult dataset.
- Nhãn là cột cuối.
Chạy: python bai_4_adult_ann.py
Model lưu tại: models/adult_ann.keras
Preprocessor lưu tại: models/adult_preprocessor.joblib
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]


def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def find_data_path():
    for path in ["data/adult.csv", "data/adults.data", "adults.csv", "adults.data"]:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Không thấy data/adults.csv hoặc data/adults.data")


def load_adult(path):
    # Đọc thử có header trước.
    df = pd.read_csv(path, skipinitialspace=True, na_values=["?", " ?", ""])

    # Nếu file không có header, pandas sẽ lấy dòng đầu làm tên cột nên cần đọc lại.
    if df.shape[1] != 15 or "income" not in [str(c).lower() for c in df.columns]:
        df = pd.read_csv(
            path,
            header=None,
            names=ADULT_COLUMNS,
            skipinitialspace=True,
            na_values=["?", " ?", ""]
        )
    else:
        df.columns = [str(c).strip().lower().replace("-", "_") for c in df.columns]
        # Đưa các tên cột phổ biến về dạng thống nhất nếu cần.
        if "class" in df.columns and "income" not in df.columns:
            df = df.rename(columns={"class": "income"})

    df = df.dropna().reset_index(drop=True)

    # Nhãn cuối: >50K là 1, <=50K là 0.
    label_col = df.columns[-1]
    y_text = df[label_col].astype(str).str.strip().str.replace(".", "", regex=False)
    y = (y_text == ">50K").astype("int64")
    X = df.drop(columns=[label_col])

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype(str).str.strip()

    return X, y


def build_model(input_dim):
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_history(history, output_path="outputs/adult_history.png"):
    plt.figure()
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Adult Income ANN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    path = find_data_path()
    X, y = load_adult(path)
    print("Dataset shape:", X.shape, y.shape)
    print("Tỉ lệ >50K:", y.mean())

    numeric_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", make_onehot_encoder(), categorical_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)
    if hasattr(X_train_p, "toarray"):
        X_train_p = X_train_p.toarray()
        X_test_p = X_test_p.toarray()

    model = build_model(input_dim=X_train_p.shape[1])
    model.summary()

    history = model.fit(
        X_train_p, y_train,
        validation_split=0.2,
        epochs=25,
        batch_size=128,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test_p, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("models/adult_ann.keras")
    joblib.dump({
        "preprocessor": preprocessor,
        "feature_columns": X.columns.tolist(),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols
    }, "models/adult_preprocessor.joblib")

    plot_history(history)

    probs = model.predict(X_test_p[:10]).reshape(-1)
    preds = (probs >= 0.5).astype(int)
    print("Dự đoán 10 dòng đầu:")
    for i, pred in enumerate(preds):
        label = ">50K" if pred == 1 else "<=50K"
        real = ">50K" if int(y_test.iloc[i]) == 1 else "<=50K"
        print(f"Dòng {i}: dự đoán = {label}, thực tế = {real}, xác suất >50K = {probs[i]:.4f}")


if __name__ == "__main__":
    main()
