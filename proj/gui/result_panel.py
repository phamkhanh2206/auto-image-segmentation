import cv2
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QFrame, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QTableWidget, QTableWidgetItem, QPushButton, QHeaderView, QAbstractItemView)
from .widgets import to_qimage


class ResultPanel(QFrame):
    export_csv = Signal()
    export_crops = Signal()
    export_all = Signal()
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        head = QHBoxLayout()
        badge = QLabel("ĐẦU RA")
        badge.setObjectName("badge_out")
        self.count = QLabel("Chưa có kết quả")
        self.count.setStyleSheet("font-weight:700; font-size:15px;")
        head.addWidget(badge)
        head.addWidget(self.count, 1)
        lay.addLayout(head)
        self.stat = QLabel("")
        self.stat.setObjectName("rowlbl")
        lay.addWidget(self.stat)

        self.thumbs = QListWidget()
        self.thumbs.setViewMode(QListWidget.IconMode)
        self.thumbs.setIconSize(QSize(58, 58))
        self.thumbs.setResizeMode(QListWidget.Adjust)
        self.thumbs.setMovement(QListWidget.Static)
        self.thumbs.setSpacing(4)
        self.thumbs.setFixedHeight(200)
        self.thumbs.setUniformItemSizes(True)
        lay.addWidget(self.thumbs)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "Diện tích", "Tâm x", "Tâm y", "Độ tròn"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        for text, signal in (("CSV", self.export_csv), ("Ảnh cắt", self.export_crops), ("Xuất tất cả", self.export_all)):
            b = QPushButton(text)
            b.setObjectName("flat")
            b.clicked.connect(signal.emit)
            buttons.addWidget(b)
        lay.addLayout(buttons)

        self.table.itemSelectionChanged.connect(self.on_row_selected)
        self.thumbs.itemClicked.connect(lambda item: self.selected.emit(item.data(Qt.UserRole)))

    def on_row_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.selected.emit(int(self.table.item(rows[0].row(), 0).text()))

    def set_objects(self, objs):
        self.count.setText(f"{len(objs)} đối tượng")
        self.thumbs.clear()
        self.table.setRowCount(0)
        if not objs:
            self.stat.setText("")
            return
        areas = [o.area for o in objs]
        self.stat.setText(f"diện tích {min(areas)}–{max(areas)} px, trung bình {sum(areas) / len(areas):.0f} px")

        for o in objs:
            img = o.crop_norm if o.crop_norm is not None else o.crop
            h, w = img.shape[:2]
            s = 58.0 / max(h, w)
            small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            item = QListWidgetItem(QIcon(QPixmap.fromImage(to_qimage(small))), f"#{o.id}")
            item.setData(Qt.UserRole, o.id)
            item.setSizeHint(QSize(70, 80))
            self.thumbs.addItem(item)

        self.table.setRowCount(len(objs))
        for r, o in enumerate(objs):
            values = (o.id, o.area, f"{o.centroid[0]:.0f}", f"{o.centroid[1]:.0f}", f"{o.circularity:.2f}")
            for c, v in enumerate(values):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, item)
