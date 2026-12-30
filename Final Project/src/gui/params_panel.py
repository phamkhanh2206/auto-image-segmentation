from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QScrollArea
from imgproc import PipelineConfig
from .widgets import ParamSlider, ParamCombo, ParamCheck


class ParamsPanel(QScrollArea):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        root = QWidget()
        root.setObjectName("root")
        self.setWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 6, 6, 0)
        lay.setSpacing(6)
        self.w = {}     # tên tham số (vd "seg.method") -> widget tương ứng

        lay.addWidget(self.make_pre_group())
        lay.addWidget(self.make_geo_group())
        lay.addWidget(self.make_seg_group())
        lay.addStretch(1)
        self.set_config(PipelineConfig())

    def add(self, box_layout, key, widget):
        self.w[key] = widget
        widget.changed.connect(self.changed.emit)
        box_layout.addWidget(widget)

    def make_group(self, title, key):
        box = QGroupBox(title)
        box.setCheckable(True)
        box.setChecked(True)
        self.w[key] = box
        box.toggled.connect(lambda _: self.changed.emit())
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 14, 8, 8)
        return box, lay

    def make_hint(self, lay):
        label = QLabel("—")
        label.setObjectName("hint")
        label.setWordWrap(True)
        lay.addWidget(label)
        return label

    def make_pre_group(self):
        box, l = self.make_group("1  Tiền xử lý", "pre.enabled")
        self.add(l, "pre.denoise", ParamCombo("Khử nhiễu", [
            ("none", "Không"), ("median", "Median"), ("gaussian", "Gaussian"), ("bilateral", "Bilateral"),
            ("median+bilateral", "Median + Bilateral"), ("nlm", "Non-local means")]))
        self.add(l, "pre.median_k", ParamSlider("Kernel median", 3, 15, 3, step=2, odd=True))
        self.add(l, "pre.bilateral_sigma", ParamSlider("Bilateral σ", 5, 150, 40, step=5))
        self.add(l, "pre.fix_illum", ParamCheck("Sửa chiếu sáng không đều", True))
        self.add(l, "pre.illum_size", ParamSlider("Cỡ nền (px)", 0, 201, 0, step=2, zero_text="tự động"))
        self.add(l, "pre.clahe_clip", ParamSlider("CLAHE", 0, 6, 0, step=0.5, decimals=1, zero_text="tắt"))
        self.add(l, "pre.sharpen", ParamSlider("Làm nét", 0, 2, 0, step=0.1, decimals=1, zero_text="tắt"))
        self.hint_pre = self.make_hint(l)
        return box

    def make_geo_group(self):
        box, l = self.make_group("2  Chỉnh hình học", "geo.enabled")
        self.add(l, "geo.auto_deskew", ParamCheck("Tự phát hiện góc nghiêng", True))
        self.add(l, "geo.auto_perspective", ParamCheck("Nắn phối cảnh (ảnh chụp nghiêng)", False))
        self.add(l, "geo.manual_angle", ParamSlider("Chỉnh tay (°)", -45, 45, 0, step=0.5, decimals=1))
        self.add(l, "geo.auto_crop", ParamCheck("Tự cắt viền trống", True))
        self.add(l, "geo.crop_px", ParamSlider("Cắt thêm (px)", 0, 60, 0, step=1))
        row = QWidget()
        row_lay = QHBoxLayout(row)
        row_lay.setContentsMargins(0, 0, 0, 0)
        for key, text in (("geo.flip_h", "Lật ngang"), ("geo.flip_v", "Lật dọc")):
            cb = ParamCheck(text)
            cb.changed.connect(self.changed.emit)
            self.w[key] = cb
            row_lay.addWidget(cb)
        l.addWidget(row)
        self.add(l, "geo.shift_x", ParamSlider("Dịch X (px)", -150, 150, 0, step=5))
        self.add(l, "geo.shift_y", ParamSlider("Dịch Y (px)", -150, 150, 0, step=5))
        self.hint_geo = self.make_hint(l)
        return box

    def make_seg_group(self):
        box, l = self.make_group("3  Phân đoạn && tách đối tượng", "seg.enabled")   # && để hiện 1 dấu &
        self.add(l, "seg.method", ParamCombo("Phương pháp", [
            ("sauvola", "Sauvola (cục bộ)"), ("otsu", "Otsu (toàn cục)"), ("auto", "Tự chọn Otsu/Sauvola"),
            ("niblack", "Niblack (cục bộ)"), ("adaptive_gauss", "Adaptive Gaussian"), ("manual", "Thủ công")]))
        self.add(l, "seg.objects", ParamCombo("Vật là", [
            ("auto", "Tự nhận (sáng/tối)"), ("bright", "Sáng hơn nền"), ("dark", "Tối hơn nền")]))
        self.add(l, "seg.threshold", ParamSlider("Ngưỡng (thủ công)", 0, 255, 128, step=1))
        self.add(l, "seg.window", ParamSlider("Cửa sổ cục bộ", 5, 151, 21, step=2, odd=True))
        self.add(l, "seg.k", ParamSlider("Hệ số k", 0.0, 0.5, 0.1, step=0.02, decimals=2))
        self.add(l, "seg.morph_k", ParamSlider("Morphology", 0, 15, 3, step=1, zero_text="tắt"))
        self.add(l, "seg.fill_holes", ParamCheck("Lấp lỗ trong vật", True))
        self.add(l, "obj.split_touching", ParamCheck("Tách vật dính (watershed)", True))
        self.add(l, "obj.h_ratio", ParamSlider("Độ sâu h", 0.0, 0.4, 0.04, step=0.01, decimals=2))
        self.add(l, "obj.min_area", ParamSlider("Diện tích min", 0, 2000, 30, step=5))
        self.add(l, "obj.max_area", ParamSlider("Diện tích max", 0, 50000, 0, step=500, zero_text="không"))
        self.add(l, "obj.border_clear", ParamCheck("Bỏ vật chạm biên ảnh", False))
        self.add(l, "obj.normalize", ParamCheck("Xoay thẳng từng vật khi xuất", False))
        self.hint_seg = self.make_hint(l)
        return box

    def get_config(self):
        cfg = PipelineConfig()
        for key, wd in self.w.items():
            group, name = key.split(".")
            if isinstance(wd, QGroupBox):
                value = wd.isChecked()
            else:
                value = wd.value()
            setattr(getattr(cfg, group), name, value)
        return cfg

    def set_config(self, cfg):
        for key, wd in self.w.items():
            group, name = key.split(".")
            value = getattr(getattr(cfg, group), name)
            if isinstance(wd, QGroupBox):
                wd.blockSignals(True)
                wd.setChecked(bool(value))
                wd.blockSignals(False)
            else:
                wd.set_value(value)

    def show_info(self, info):
        pre = []
        if "noise_sigma_in" in info:
            pre.append(f"nhiễu σ ≈ {info['noise_sigma_in']:.1f}")
        if "illum_size" in info:
            pre.append(f"cỡ nền tự chọn {info['illum_size']} px")
        self.hint_pre.setText("Tự ước lượng: " + ", ".join(pre) if pre else "—")

        if info.get("perspective"):
            self.hint_geo.setText("Đã nắn phối cảnh theo 4 góc tờ giấy")
        elif self.w["geo.auto_perspective"].isChecked():
            self.hint_geo.setText("Không tìm thấy khung tờ giấy (cần thấy đủ 4 góc trên nền khác màu); dùng xoay thường")
        elif "angle_detected" in info:
            a, c = info["angle_detected"], info.get("angle_confidence", 0)
            if a:
                self.hint_geo.setText(f"Góc nghiêng phát hiện: {-a:+.1f}° (dương = nghiêng ngược chiều kim đồng hồ; tin cậy {c:.2f})")
            else:
                self.hint_geo.setText(f"Không phát hiện góc nghiêng rõ (tin cậy {c:.2f}); giữ nguyên")

        seg = []
        if "method" in info:
            seg.append(f"dùng {info['method']}")
        if "otsu_eta" in info:
            seg.append(f"η = {info['otsu_eta']:.2f}")
        bright = info.get("polarity_bright", info.get("seg_polarity_bright"))
        if bright is not None:
            seg.append("vật sáng hơn nền" if bright else "vật tối hơn nền")
        self.hint_seg.setText(", ".join(seg) if seg else "—")
