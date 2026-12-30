# Xử lý ảnh tự động: từ một ảnh đầu vào đến từng đối tượng riêng lẻ

Ứng dụng xử lý ảnh bằng các phương pháp cổ điển (không dùng mạng nơ-ron): tiền xử lý, chỉnh hình học, phân ngưỡng thích nghi và tách đối tượng. Có giao diện PySide6 và dòng lệnh.

Đồ án cuối kỳ môn Thực hành Lập trình DSP (ELT3246), Trường Đại học Công nghệ – ĐHQGHN.

![Giao diện ứng dụng](gui.png)

## Tính năng

- **Tiền xử lý:** khử nhiễu, sửa chiếu sáng không đều, CLAHE, làm nét.
- **Chỉnh hình học:** tự phát hiện góc nghiêng, nắn phối cảnh, xoay, lật, dịch, cắt viền.
- **Phân đoạn:** Sauvola (mặc định), Otsu, Niblack, adaptive Gaussian, ngưỡng tay.
- **Tách đối tượng:** tách vật dính bằng h-maxima và watershed, lọc, đánh số, xuất ảnh cắt và CSV.

## Cài đặt

```bash
git clone https://github.com/phamkhanh2206/auto-image-segmentation.git
cd "auto-image-segmentation/Final Project/src"
pip install -r requirements.txt
```

## Hướng dẫn chạy

```bash
python main.py                              # giao diện
python cli.py anh.png --out ketqua/         # một ảnh hoặc cả thư mục ảnh
python cli.py anh.png --out ketqua/ --method otsu --min-area 60 --no-geo
```

| Tham số | Ý nghĩa |
|---|---|
| `--method` | `sauvola`, `otsu`, `auto`, `niblack`, `adaptive_gauss` |
| `--objects` | Vật sáng hay tối: `auto`, `bright`, `dark` |
| `--min-area` | Diện tích đối tượng tối thiểu (mặc định 30) |
| `--h` | Độ sâu h-maxima (mặc định 0.04; 0 là không tách vật dính) |
| `--perspective` | Nắn phối cảnh theo 4 góc tờ giấy |
| `--normalize` | Xoay thẳng từng đối tượng khi xuất |
| `--no-pre`, `--no-geo`, `--no-seg`, `--no-split` | Tắt từng bước |

## Kết quả

F1 ở ngưỡng IoU 0.5, so với phương án cơ sở chỉ dùng ngưỡng Otsu:

| Bộ ảnh | Otsu | Pipeline đầy đủ |
|---|---|---|
| Ảnh tổng hợp (50 ảnh) | 0.685 | 0.939 |
| DSB2018 test (50 ảnh) | 0.758 | 0.882 |

Tham số được chọn trên tập tune, tách riêng với tập test.

## Kiểm thử và đánh giá

```bash
python -m unittest discover -s tests
```

Để chạy lại đánh giá trên bộ ảnh có sẵn, giải nén `Final Project/dataset.zip` vào thư mục `Final Project`, rồi chạy trong `src`:

```bash
python -m evaluation.run_eval --data ../dataset --out evaluation/results
```

Nếu muốn dựng lại bộ ảnh từ đầu, tải [dsb2018.zip](https://github.com/stardist/stardist/releases/download/0.1.0/dsb2018.zip), giải nén rồi chạy:

```bash
python -m evaluation.build_dataset --dsb duong_dan/dsb2018 --out dataset
python -m evaluation.run_eval --data dataset --out evaluation/results
```

## Cấu trúc

`Final Project/dataset.zip` là bộ ảnh đánh giá, `Final Project/result.zip` là kết quả đã chạy. Mã nguồn nằm trong `Final Project/src`:

```
main.py         chạy giao diện
cli.py          chạy dòng lệnh
imgproc/        thuật toán, không phụ thuộc giao diện
gui/            giao diện PySide6
evaluation/     dựng bộ ảnh, chọn tham số, đánh giá
tests/          8 kiểm thử nhanh
```

## Hạn chế

- Ngưỡng phát hiện góc nghiêng được chỉnh trên ảnh tổng hợp, mới thử rất ít trên ảnh thật.
- Chế độ `auto` không cải thiện thêm so với Sauvola.
- Với ảnh đồng xu mẫu, nên bật bỏ vật chạm biên và đặt diện tích tối thiểu khoảng 300 trong giao diện.

## Nhóm 10

- Trần Huy Hoàng
- Hoàng Minh Hưng
- Phạm Ngọc Khánh

Giảng viên hướng dẫn: TS. Nguyễn Hồng Thịnh, ThS. Lê Quốc Anh.
