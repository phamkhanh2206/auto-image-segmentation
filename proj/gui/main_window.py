import os
import cv2
from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QFileDialog,
                               QMessageBox, QFrame, QComboBox, QButtonGroup, QApplication, QToolButton, QSizePolicy)
from imgproc import run_pipeline
from imgproc.objects import export_objects
from imgproc.utils import read_image, write_image, auto_contrast
from .params_panel import ParamsPanel
from .result_panel import ResultPanel
from .widgets import ImageView, to_qimage

STAGES = [("original", "Gốc"), ("pre", "① Tiền xử lý"), ("geo", "② Chỉnh hình"),
          ("mask", "③ Mặt nạ"), ("objects", "③ Đối tượng")]

STAGE_TEXT = {"original": "ảnh gốc sau chỉnh hình", "pre": "sau tiền xử lý (khung gốc)",
              "geo": "sau chỉnh hình", "mask": "mặt nạ nhị phân", "objects": "đối tượng đã tách, gán ID"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hệ thống xử lý ảnh tự động")
        self.resize(1500, 920)
        self.image = None
        self.path = None
        self.result = None
        self.stage = "objects"

        # khi kéo thanh trượt, đợi 250 ms rồi mới chạy để không bị giật
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.run)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.make_header())

        body = QHBoxLayout()
        body.setContentsMargins(12, 12, 12, 12)
        body.setSpacing(12)
        self.params = ParamsPanel()
        self.params.setFixedWidth(360)
        self.params.changed.connect(self.on_param_changed)
        body.addWidget(self.params)
        body.addWidget(self.make_center(), 1)
        self.results = ResultPanel()
        self.results.setFixedWidth(360)
        self.results.export_csv.connect(lambda: self.export("csv"))
        self.results.export_crops.connect(lambda: self.export("crops"))
        self.results.export_all.connect(lambda: self.export("all"))
        body.addWidget(self.results)
        outer.addLayout(body, 1)
        self.statusBar().showMessage("Mở một ảnh để bắt đầu (nút «Mở ảnh»)")

    def make_header(self):
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(54)
        lay = QHBoxLayout(header)
        lay.setContentsMargins(20, 0, 20, 0)
        lay.setSpacing(12)
        title = QLabel("Hệ thống xử lý ảnh tự động")
        title.setObjectName("title")
        sub = QLabel("Cải thiện → Chỉnh hình học → Tách đối tượng")
        sub.setObjectName("subtitle")
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addStretch(1)

        b_open = QPushButton("Mở ảnh")
        b_open.clicked.connect(self.open_image)
        self.mode = QComboBox()
        self.mode.addItem("Chế độ: Tự chạy khi chỉnh", "live")
        self.mode.addItem("Chế độ: Chạy khi bấm nút", "manual")
        b_run = QPushButton("Chạy toàn bộ")
        b_run.setObjectName("run")
        b_run.clicked.connect(self.run)
        b_export = QPushButton("Xuất kết quả")
        b_export.setObjectName("export")
        b_export.clicked.connect(lambda: self.export("all"))
        for w in (b_open, self.mode, b_run, b_export):
            lay.addWidget(w)
        return header

    def make_center(self):
        card = QFrame()
        card.setObjectName("card")
        v = QVBoxLayout(card)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(8)
        cap = QLabel("XEM KẾT QUẢ THEO TỪNG BƯỚC")
        cap.setObjectName("cardtitle")
        v.addWidget(cap)

        strip = QHBoxLayout()
        strip.setSpacing(4)
        self.stage_btns = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for i, (key, name) in enumerate(STAGES):
            b = QToolButton()
            b.setText(name)
            b.setObjectName("stage")
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setIconSize(QSize(84, 58))
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.clicked.connect(lambda _, k=key: self.set_stage(k))
            group.addButton(b)
            self.stage_btns[key] = b
            strip.addWidget(b)
            if i < len(STAGES) - 1:
                arrow = QLabel("›")
                arrow.setStyleSheet("color:#9aa5bb; font-size:16px;")
                arrow.setFixedWidth(8)
                strip.addWidget(arrow)
        v.addLayout(strip)
        self.stage_btns["objects"].setChecked(True)

        panes = QHBoxLayout()
        panes.setSpacing(12)
        self.view_in = ImageView("Chưa có ảnh")
        self.view_out = ImageView("")
        self.lbl_in = QLabel("Ảnh đầu vào")
        self.lbl_in.setObjectName("panehead")
        self.lbl_out = QLabel("Kết quả: " + STAGE_TEXT["objects"])
        self.lbl_out.setObjectName("panehead")
        for badge, badge_name, label, view in (("ĐẦU VÀO", "badge_in", self.lbl_in, self.view_in),
                                               ("ĐẦU RA", "badge_out", self.lbl_out, self.view_out)):
            col = QVBoxLayout()
            row = QHBoxLayout()
            b = QLabel(badge)
            b.setObjectName(badge_name)
            row.addWidget(b)
            row.addWidget(label, 1)
            col.addLayout(row)
            col.addWidget(view, 1)
            panes.addLayout(col, 1)
        v.addLayout(panes, 1)
        return card

    def open_image(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh", "", "Ảnh (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        try:
            self.image = read_image(path)
        except Exception as e:
            QMessageBox.warning(self, "Không đọc được ảnh", str(e))
            return
        self.path = path
        self.view_in.set_array(auto_contrast(self.image))
        self.statusBar().showMessage(f"{os.path.basename(path)}  ·  {self.image.shape[1]} × {self.image.shape[0]}")
        self.run()

    def on_param_changed(self):
        if self.image is not None and self.mode.currentData() == "live":
            self.timer.start()

    def run(self):
        if self.image is None:
            self.statusBar().showMessage("Chưa có ảnh: bấm «Mở ảnh»")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.result = run_pipeline(self.image, self.params.get_config())
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Lỗi khi xử lý", f"{type(e).__name__}: {e}")
            return
        QApplication.restoreOverrideCursor()

        r = self.result
        self.params.show_info(r.info)
        self.results.set_objects(r.objects)
        self.refresh_view()
        self.refresh_strip()
        t = r.timings
        self.statusBar().showMessage(
            f"{os.path.basename(self.path or '')}  ·  {len(r.objects)} đối tượng  ·  "
            f"tiền xử lý {t['preprocess'] * 1000:.0f} ms, chỉnh hình {t['geometry'] * 1000:.0f} ms, "
            f"phân đoạn {t['segment'] * 1000:.0f} ms, tách vật {t['objects'] * 1000:.0f} ms")

    def stage_image(self, key):
        r = self.result
        images = {"original": auto_contrast(r.view), "pre": r.pre, "geo": r.geo_img,
                  "mask": r.mask, "objects": r.overlay}
        return images[key]

    def set_stage(self, key):
        self.stage = key
        self.refresh_view()

    def refresh_view(self):
        if self.result is None:
            return
        self.view_out.set_array(self.stage_image(self.stage))
        self.lbl_out.setText("Kết quả: " + STAGE_TEXT[self.stage])

    def refresh_strip(self):
        for key, btn in self.stage_btns.items():
            img = self.stage_image(key)
            h, w = img.shape[:2]
            s = min(110 / w, 76 / h)
            small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            btn.setIcon(QIcon(QPixmap.fromImage(to_qimage(small))))

    def export(self, what):
        if self.result is None:
            QMessageBox.information(self, "Chưa có kết quả", "Hãy mở ảnh và chạy trước.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu")
        if folder:
            try:
                self.export_to(folder, what)
            except OSError as e:
                QMessageBox.warning(self, "Không lưu được", str(e))

    def export_to(self, folder, what="all"):
        r = self.result
        if what == "csv":
            export_objects(folder, r.objects, r.labels, crops=False)
        elif what == "crops":
            export_objects(folder, r.objects, r.labels, csv_file=False)
        else:
            export_objects(folder, r.objects, r.labels, overlay=r.overlay, mask=r.mask)
            write_image(os.path.join(folder, "corrected.png"), r.view)
        self.statusBar().showMessage(f"Đã lưu vào {folder}")
