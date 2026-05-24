# Bài làm Lab ANN

Bộ code này giải 6 bài tập trong file Lab ANN:

1. ANN nhận dạng ảnh CIFAR10.
2. ANN nhận dạng ảnh chữ số MNIST.
3. ANN nhận dạng ảnh Cat/Dog.
4. ANN dự báo thu nhập Adult: `>50K` hoặc `<=50K`.
5. ANN dự báo chất lượng xe Car Evaluation.
6. Triển khai web bằng Flask cho câu 1-5.

## Cài thư viện

```bash
pip install -r requirements.txt
```

## Cách chạy từng bài

```bash
python bai_1_cifar10_ann.py
python bai_2_mnist_ann.py
python bai_3_catdog_ann.py
python bai_4_adult_ann.py
python bai_5_car_ann.py
```

Sau khi chạy, model sẽ được lưu trong thư mục `models/`.

## Chuẩn bị dữ liệu

### Bài 1
Không cần file dữ liệu, chương trình tự tải CIFAR10 từ TensorFlow.

### Bài 2
Nếu có file của giảng viên, đặt:

```text
data/mnist_train.csv
data/mnist_test.csv
```

File cần có cột đầu là label, 784 cột sau là pixel. Nếu chưa có file, code tự dùng MNIST có sẵn trong TensorFlow.

### Bài 3
Đặt ảnh Cat/Dog theo dạng:

```text
data/catdog/cat/*.jpg
data/catdog/dog/*.jpg
```

Hoặc đặt chung trong `data/catdog/`, nhưng tên file phải có chữ `cat` hoặc `dog`.

### Bài 4
Đặt file Adult:

```text
data/adult.csv
```

Hoặc:

```text
data/adult.data
```

Nhãn là cột cuối, gồm `>50K` hoặc `<=50K`.

### Bài 5
Đặt file Car:

```text
data/car.csv
```

Hoặc:

```text
data/car.data
```

Nhãn là cột cuối, thường gồm `unacc`, `acc`, `good`, `vgood`.

## Chạy Flask bài 6

Cần chạy các bài 1-5 trước để tạo model, sau đó chạy:

```bash
cd flask_app
python app.py
```

Mở trình duyệt tại:

```text
http://127.0.0.1:5000
```
