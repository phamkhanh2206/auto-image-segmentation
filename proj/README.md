# Xử lý ảnh tự động: tiền xử lý → chỉnh hình học → phân đoạn ngưỡng thích nghi → tách đối tượng

## Cấu trúc
```
main.py                 chạy giao diện (PySide6)
cli.py                  chạy dòng lệnh, không cần GUI
imgproc/                thuật toán (không phụ thuộc GUI)
  config.py             toàn bộ tham số (dataclass)
  preprocess.py         khử nhiễu, sửa sáng không đều (top-hat), CLAHE, làm nét
  geometry.py           phát hiện góc nghiêng (Hough), xoay/lật/dịch/cắt viền gộp 1 ma trận
  segmentation.py       Sauvola, Otsu, Niblack, adaptive Gaussian, ngưỡng tay, "auto"
  objects.py            tách vật dính (h-maxima + watershed), lọc, xuất crop/CSV
  pipeline.py           nối các bước: run_pipeline(img, cfg)
  metrics.py            PSNR/SSIM, Dice/IoU, F1@IoU0.5, sai số đếm
  synth.py              sinh ảnh tổng hợp có đáp án chuẩn
gui/                    giao diện (style, widgets, panel tham số, panel kết quả, cửa sổ chính)
evaluation/             build_dataset.py, tune.py, run_eval.py
tests/test_smoke.py     8 test nhanh
```

## Cài đặt và chạy
```
pip install -r requirements.txt
python main.py                                   # GUI
python cli.py anh.png --out ketqua/              # 1 ảnh (hoặc thư mục ảnh)
python cli.py anh.png --out kq/ --method otsu --min-area 60 --no-geo
python -m unittest discover -s tests
python -m evaluation.run_eval --data ../dataset --out evaluation/results
```
Tham số CLI: `--method sauvola|otsu|auto|niblack|adaptive_gauss`, `--objects auto|bright|dark`,
`--min-area`, `--h` (độ sâu h-maxima, 0 = không tách vật dính), `--no-pre`, `--no-geo`, `--no-split`, `--normalize`.

## Lưu ý trung thực
- Sauvola (k=0.1, h_ratio=0.04) là mặc định vì tốt hơn Otsu trên tập tune. Chế độ `auto` (chọn theo hiệu quả Otsu) **không** cải thiện thêm so với Sauvola.
- Ngưỡng phát hiện góc nghiêng được chỉnh trên ảnh tổng hợp; ảnh thật xoay duy nhất để thử là `page.png`.
- Tham số được chỉnh trên tập tune, tách riêng với tập test.
- Ảnh đồng xu: dùng border_clear=True và min_area≈300 cho kết quả hợp lý (24 vật).
- GUI mới được kiểm thử ở chế độ offscreen, chưa chạy trên máy người dùng.
