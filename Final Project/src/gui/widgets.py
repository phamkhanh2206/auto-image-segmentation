import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QSlider, QComboBox, QCheckBox, QSizePolicy


def to_qimage(arr):
    a = np.ascontiguousarray(arr)
    h, w = a.shape[:2]
    if a.ndim == 2:
        return QImage(a.data, w, h, a.strides[0], QImage.Format_Grayscale8).copy()
    return QImage(a.data, w, h, a.strides[0], QImage.Format_BGR888).copy()


class ParamSlider(QWidget):
    # QSlider chỉ có số nguyên nên lưu chỉ số 0..n, giá trị thật = lo + chỉ số * step
    changed = Signal()

    def __init__(self, label, lo, hi, value, step=1, decimals=0, odd=False, zero_text=None, label_width=120):
        super().__init__()
        self.lo, self.step, self.decimals = lo, step, decimals
        self.odd, self.zero_text = odd, zero_text
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.lbl = QLabel(label)
        self.lbl.setObjectName("rowlbl")
        self.lbl.setFixedWidth(label_width)
        self.sl = QSlider(Qt.Horizontal)
        self.sl.setRange(0, int(round((hi - lo) / step)))
        self.val = QLabel()
        self.val.setObjectName("valuelbl")
        self.val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val.setFixedWidth(60)
        lay.addWidget(self.lbl)
        lay.addWidget(self.sl, 1)
        lay.addWidget(self.val)
        self.set_value(value)
        self.sl.valueChanged.connect(self.on_move)

    def raw_value(self):
        v = self.lo + self.sl.value() * self.step
        if self.odd and int(round(v)) % 2 == 0:
            v += 1
        return v

    def on_move(self, _):
        self.show_value()
        self.changed.emit()

    def show_value(self):
        v = self.raw_value()
        if self.zero_text and v == 0:
            self.val.setText(self.zero_text)
        else:
            self.val.setText(f"{v:.{self.decimals}f}")

    def value(self):
        v = self.raw_value()
        if self.decimals == 0:
            return int(round(v))
        return float(v)

    def set_value(self, v):
        self.sl.blockSignals(True)      # đặt giá trị bằng code thì không phát tín hiệu changed
        self.sl.setValue(int(round((v - self.lo) / self.step)))
        self.sl.blockSignals(False)
        self.show_value()


class ParamCombo(QWidget):
    changed = Signal()

    def __init__(self, label, items, label_width=120):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.lbl = QLabel(label)
        self.lbl.setObjectName("rowlbl")
        self.lbl.setFixedWidth(label_width)
        self.cb = QComboBox()
        for value, text in items:
            self.cb.addItem(text, value)
        lay.addWidget(self.lbl)
        lay.addWidget(self.cb, 1)
        self.cb.currentIndexChanged.connect(lambda _: self.changed.emit())

    def value(self):
        return self.cb.currentData()

    def set_value(self, v):
        i = self.cb.findData(v)
        self.cb.blockSignals(True)
        self.cb.setCurrentIndex(max(i, 0))
        self.cb.blockSignals(False)


class ParamCheck(QCheckBox):
    changed = Signal()

    def __init__(self, text, value=False):
        super().__init__(text)
        self.setChecked(value)
        self.toggled.connect(lambda _: self.changed.emit())

    def value(self):
        return self.isChecked()

    def set_value(self, v):
        self.blockSignals(True)
        self.setChecked(bool(v))
        self.blockSignals(False)


class ImageView(QLabel):
    def __init__(self, placeholder=""):
        super().__init__(placeholder)
        self.setObjectName("imgview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.pix = None

    def set_array(self, arr):
        self.pix = None if arr is None else QPixmap.fromImage(to_qimage(arr))
        self.draw()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.draw()

    def draw(self):
        if self.pix is None:
            self.setPixmap(QPixmap())
            return
        self.setPixmap(self.pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
