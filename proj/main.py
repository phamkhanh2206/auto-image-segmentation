# Chạy giao diện:  python main.py [đường dẫn ảnh]
import sys
from PySide6.QtWidgets import QApplication
from gui.main_window import MainWindow
from gui.style import QSS


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_image(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
