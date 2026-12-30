INK = "#1d2433"; MUTED = "#6b7488"; LINE = "#dde2ea"; BG = "#f3f5f8"
ACC = "#2563eb"; ACC_BG = "#e8f0ff"; OK = "#0f9d6b"; VIOLET = "#7c3aed"; DARK = "#111a2e"

QSS = f"""
QWidget {{ color:{INK}; font-size:13px; }}
QMainWindow, #root {{ background:{BG}; }}
#header {{ background:{DARK}; }}
#header QLabel {{ color:white; }}
#title {{ font-size:16px; font-weight:700; }}
#subtitle {{ color:#9fb0d0; }}
#header QPushButton {{ color:white; background:#1c2742; border:1px solid #3a4a70; border-radius:7px; padding:7px 14px; font-weight:600; }}
#header QPushButton:hover {{ background:#26345a; }}
#header QPushButton#run {{ background:{ACC}; border-color:{ACC}; }}
#header QPushButton#export {{ background:{OK}; border-color:{OK}; }}
#header QComboBox {{ color:white; background:#1c2742; border:1px solid #3a4a70; border-radius:7px; padding:6px 10px; }}
#header QComboBox QAbstractItemView {{ color:{INK}; background:white; selection-background-color:{ACC_BG}; selection-color:{INK}; }}
.card, QFrame#card {{ background:white; border:1px solid {LINE}; border-radius:10px; }}
QLabel#cardtitle {{ color:{MUTED}; font-size:11px; font-weight:700; padding:2px 0; }}
QGroupBox {{ background:white; border:1px solid {LINE}; border-radius:8px; margin-top:24px; padding:6px 8px 8px 8px; font-weight:700; }}
QGroupBox::title {{ subcontrol-origin:margin; subcontrol-position:top left; left:8px; top:2px; padding:0 4px; color:{INK}; }}
QGroupBox::indicator {{ width:14px; height:14px; }}
QLabel#hint {{ color:{OK}; background:#e8f8f1; border:1px solid #bfe8d6; border-radius:6px; padding:4px 8px; font-size:12px; }}
QLabel#note {{ color:#b45309; background:#fff7ea; border:1px solid #f6d9a8; border-radius:6px; padding:4px 8px; font-size:12px; }}
QLabel#valuelbl {{ font-weight:600; }}
QLabel#rowlbl {{ color:{MUTED}; font-size:12px; }}
QSlider::groove:horizontal {{ height:4px; background:#d5dbe6; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{ACC}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:white; border:2px solid {ACC}; width:12px; height:12px; margin:-6px 0; border-radius:8px; }}
QComboBox {{ border:1px solid {LINE}; border-radius:6px; padding:3px 8px; background:white; }}
QCheckBox {{ spacing:8px; }}
QPushButton#tab {{ border:1px solid {LINE}; border-radius:7px; padding:6px 12px; background:white; color:{MUTED}; }}
QPushButton#tab:checked {{ background:{ACC}; border-color:{ACC}; color:white; font-weight:600; }}
QToolButton#stage {{ border:2px solid transparent; border-radius:8px; background:transparent; color:{MUTED}; font-size:11px; padding:4px; }}
QToolButton#stage:checked {{ border-color:{ACC}; background:{ACC_BG}; color:{ACC}; font-weight:700; }}
QLabel#badge_in {{ background:{VIOLET}; color:white; border-radius:9px; padding:1px 8px; font-size:10px; font-weight:700; }}
QLabel#badge_out {{ background:{OK}; color:white; border-radius:9px; padding:1px 8px; font-size:10px; font-weight:700; }}
QLabel#imgview {{ background:#0f172a; border-radius:0 0 6px 6px; color:#7d8aa6; }}
QLabel#panehead {{ font-weight:600; }}
QTableWidget {{ border:1px solid {LINE}; gridline-color:#eef1f6; }}
QHeaderView::section {{ background:#f7f9fc; color:{MUTED}; border:none; border-bottom:1px solid {LINE}; padding:3px 6px; font-weight:600; }}
QListWidget {{ border:none; }}
QPushButton#flat {{ border:1px solid {LINE}; border-radius:7px; padding:7px 6px; background:white; font-weight:600; }}
QPushButton#flat:hover {{ background:#f3f6fb; }}
QScrollArea {{ border:none; background:{BG}; }}
QScrollArea > QWidget > QWidget {{ background:{BG}; }}
QStatusBar {{ background:#e7ebf2; color:{MUTED}; font-size:11px; }}
"""
