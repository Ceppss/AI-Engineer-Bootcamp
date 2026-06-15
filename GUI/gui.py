# face2bmi_gui.py — versi REGRESI (nilai BMI + kategori + gauge). 2 tab, webcam real-time.
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
import mediapipe as mp

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QFrame, QSizePolicy, QTabWidget, QMessageBox
)
from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QColor, QBrush, QPen
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QRectF

# ===================== Konfigurasi =====================
MODEL_PATH  = "best_model.pt"
IMG_SIZE    = 224
FACE_MARGIN = 0.30
MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# batas kategori WHO + warna
BMI_BINS  = [0, 18.5, 25.0, 30.0, 99]
CAT_NAMES = ["Underweight", "Normal", "Overweight", "Obese"]
CAT_COLORS = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444"]
GAUGE_MIN, GAUGE_MAX = 15.0, 40.0   # rentang tampilan gauge

def bmi_to_cat(bmi):
    for i in range(4):
        if BMI_BINS[i] <= bmi < BMI_BINS[i+1]:
            return i
    return 3

# ===================== Model & deteksi =====================
def load_model():
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    m.to(DEVICE).eval()
    return m

_detector = mp.solutions.face_detection.FaceDetection(
    model_selection=1, min_detection_confidence=0.5)

def detect_face_box(image_bgr, margin=FACE_MARGIN):
    h, w = image_bgr.shape[:2]
    res = _detector.process(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return None
    det = max(res.detections, key=lambda d: d.score[0])
    b = det.location_data.relative_bounding_box
    x, y, bw, bh = int(b.xmin*w), int(b.ymin*h), int(b.width*w), int(b.height*h)
    mx, my = int(bw*margin), int(bh*margin)
    return (max(0, x-mx), max(0, y-my), min(w, x+bw+mx), min(h, y+bh+my))

def crop_face(image_bgr, margin=FACE_MARGIN):
    box = detect_face_box(image_bgr, margin)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    face = image_bgr[y0:y1, x0:x1]
    return face if face.size else None

def predict_bmi(model, face_bgr):
    face = cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB) / 255.0
    face = (face - MEAN) / STD
    t = torch.tensor(face.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return float(model(t).squeeze().cpu().numpy())

# ===================== Widget Gauge =====================
class GaugeWidget(QWidget):
    """Bar horizontal: rentang BMI berwarna per kategori + penanda nilai."""
    def __init__(self):
        super().__init__()
        self.bmi = None
        self.setMinimumHeight(70)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_bmi(self, bmi):
        self.bmi = bmi
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W = self.width(); bar_y = 28; bar_h = 16
        pad = 10; bar_w = W - 2*pad

        def x_of(val):
            val = max(GAUGE_MIN, min(GAUGE_MAX, val))
            return pad + (val - GAUGE_MIN) / (GAUGE_MAX - GAUGE_MIN) * bar_w

        # segmen warna tiap kategori
        seg_bounds = [GAUGE_MIN, 18.5, 25.0, 30.0, GAUGE_MAX]
        for i in range(4):
            x0 = x_of(seg_bounds[i]); x1 = x_of(seg_bounds[i+1])
            p.setBrush(QBrush(QColor(CAT_COLORS[i])))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(x0, bar_y, x1-x0, bar_h), 3, 3)

        # label batas
        p.setPen(QColor("#94A3B8"))
        p.setFont(QFont("Arial", 8))
        for val in [18.5, 25.0, 30.0]:
            x = x_of(val)
            p.drawText(QRectF(x-15, bar_y+bar_h+2, 30, 14), Qt.AlignCenter, str(val))

        # penanda nilai BMI (segitiga + garis)
        if self.bmi is not None:
            x = x_of(self.bmi)
            p.setPen(QPen(QColor("#FFFFFF"), 2))
            p.drawLine(int(x), bar_y-6, int(x), bar_y+bar_h+6)
            p.setBrush(QBrush(QColor("#FFFFFF")))
            p.setPen(Qt.NoPen)
            p.drawPolygon(*[
                self._pt(x, bar_y-6), self._pt(x-5, bar_y-14), self._pt(x+5, bar_y-14)])

    def _pt(self, x, y):
        from PyQt5.QtCore import QPointF
        return QPointF(x, y)

# ===================== Thread webcam =====================
class WebcamThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)
    def __init__(self, cam_index=0):
        super().__init__(); self.cam_index = cam_index; self.running = False
    def run(self):
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.error.emit("Kamera tidak bisa dibuka. Cek apakah dipakai app lain "
                            "atau ganti index kamera."); return
        self.running = True
        while self.running:
            ok, frame = cap.read()
            if not ok:
                self.error.emit("Gagal membaca frame."); break
            frame = cv2.flip(frame, 1)
            self.frame_ready.emit(frame)
            self.msleep(30)
        cap.release()
    def stop(self):
        self.running = False; self.wait()

# ===================== Panel hasil (dipakai bersama) =====================
class ResultPanel(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self); lay.setSpacing(10)
        lab = QLabel("Estimasi BMI"); lab.setStyleSheet("color:#94A3B8; font-size:12px;")
        lay.addWidget(lab)
        self.bmi_label = QLabel("—")
        self.bmi_label.setFont(QFont("Arial", 48, QFont.Bold))
        self.bmi_label.setStyleSheet("color:#FFFFFF;")
        lay.addWidget(self.bmi_label)
        self.cat_label = QLabel("")
        self.cat_label.setFont(QFont("Arial", 18, QFont.Bold))
        lay.addWidget(self.cat_label)
        line = QFrame(); line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color:#334155;")
        lay.addWidget(line)
        g = QLabel("Posisi pada rentang WHO"); g.setStyleSheet("color:#94A3B8; font-size:11px;")
        lay.addWidget(g)
        self.gauge = GaugeWidget()
        lay.addWidget(self.gauge)
        lay.addStretch()

    def show_bmi(self, bmi):
        cat = bmi_to_cat(bmi)
        self.bmi_label.setText(f"{bmi:.1f}")
        self.cat_label.setText(CAT_NAMES[cat])
        self.cat_label.setStyleSheet(f"color:{CAT_COLORS[cat]};")
        self.gauge.set_bmi(bmi)

    def clear(self, msg="—"):
        self.bmi_label.setText(msg); self.cat_label.setText("")
        self.gauge.set_bmi(None)

# ===================== Tab Upload =====================
class UploadTab(QWidget):
    def __init__(self, model, result_panel):
        super().__init__()
        self.model = model; self.result = result_panel
        lay = QVBoxLayout(self)
        self.image_label = QLabel("Belum ada gambar")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(360, 360)
        self.image_label.setStyleSheet("background:#1E293B; border-radius:8px; color:#64748B;")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.image_label)
        btn = QPushButton("Pilih Foto"); btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet("""QPushButton{background:#0EA5E9;color:white;font-weight:bold;
            padding:10px 18px;border-radius:6px;} QPushButton:hover{background:#0284C7;}""")
        btn.clicked.connect(self.open_image)
        lay.addWidget(btn)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Pilih foto", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path: return
        img = cv2.imread(path)
        if img is None:
            self.result.clear("Gagal baca file"); return
        face = crop_face(img)
        if face is None:
            self.result.clear("Tak terdeteksi")
            self.image_label.setText("Wajah tidak terdeteksi"); return
        self._show(face)
        self.result.show_bmi(predict_bmi(self.model, face))

    def _show(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.image_label.width(), self.image_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))

# ===================== Tab Webcam (real-time) =====================
class WebcamTab(QWidget):
    def __init__(self, model, result_panel):
        super().__init__()
        self.model = model; self.result = result_panel
        self.webcam = None; self.frame_count = 0; self.PREDICT_EVERY = 5
        lay = QVBoxLayout(self)
        self.image_label = QLabel("Webcam mati")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(360, 360)
        self.image_label.setStyleSheet("background:#1E293B; border-radius:8px; color:#64748B;")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.image_label)
        self.btn_cam = QPushButton("Mulai Webcam"); self.btn_cam.setCursor(Qt.PointingHandCursor)
        self.btn_cam.setStyleSheet("""QPushButton{background:#10B981;color:white;font-weight:bold;
            padding:10px 18px;border-radius:6px;} QPushButton:hover{background:#059669;}""")
        self.btn_cam.clicked.connect(self.toggle)
        lay.addWidget(self.btn_cam)

    def toggle(self):
        if self.webcam is None:
            self.webcam = WebcamThread(cam_index=0)
            self.webcam.frame_ready.connect(self.update_frame)
            self.webcam.error.connect(self.on_error)
            self.webcam.start(); self.btn_cam.setText("Stop Webcam")
        else:
            self._stop()

    def _stop(self):
        if self.webcam:
            self.webcam.stop(); self.webcam = None
        self.frame_count = 0
        self.btn_cam.setText("Mulai Webcam")
        self.image_label.setText("Webcam mati"); self.image_label.setPixmap(QPixmap())
        self.result.clear()

    def on_error(self, msg):
        self._stop(); QMessageBox.warning(self, "Error Webcam", msg)

    def update_frame(self, frame):
        box = detect_face_box(frame)
        disp = frame.copy()
        if box:
            x0, y0, x1, y1 = box
            cv2.rectangle(disp, (x0, y0), (x1, y1), (16, 185, 129), 2)
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.image_label.width(), self.image_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.frame_count += 1
        if box and self.frame_count % self.PREDICT_EVERY == 0:
            x0, y0, x1, y1 = box
            face = frame[y0:y1, x0:x1]
            if face.size:
                self.result.show_bmi(predict_bmi(self.model, face))
        elif not box:
            self.result.clear("Tak terdeteksi")

# ===================== Window utama =====================
class Face2BMIApp(QWidget):
    def __init__(self):
        super().__init__()
        self.model = load_model()
        self.setWindowTitle("Face-to-BMI (Regresi)")
        self.setMinimumSize(800, 640)
        self.setStyleSheet("""
            QWidget { background:#0F172A; color:#E2E8F0; }
            QTabWidget::pane { border:1px solid #334155; border-radius:6px; }
            QTabBar::tab { background:#1E293B; color:#94A3B8; padding:8px 20px;
                border-top-left-radius:6px; border-top-right-radius:6px; }
            QTabBar::tab:selected { background:#0EA5E9; color:white; font-weight:bold; }
        """)
        root = QVBoxLayout(self); root.setContentsMargins(24,24,24,24); root.setSpacing(12)
        title = QLabel("Face-to-BMI Estimator")
        title.setFont(QFont("Arial", 20, QFont.Bold)); title.setStyleSheet("color:#FFFFFF;")
        root.addWidget(title)
        sub = QLabel("Estimasi nilai BMI dari wajah (regresi) · bukan alat diagnosis medis")
        sub.setStyleSheet("color:#94A3B8; font-size:12px;")
        root.addWidget(sub)

        body = QHBoxLayout(); body.setSpacing(20)
        self.result_panel = ResultPanel()
        self.tabs = QTabWidget()
        self.upload_tab = UploadTab(self.model, self.result_panel)
        self.webcam_tab = WebcamTab(self.model, self.result_panel)
        self.tabs.addTab(self.upload_tab, "Upload Foto")
        self.tabs.addTab(self.webcam_tab, "Webcam")
        self.tabs.currentChanged.connect(self.on_tab_change)
        body.addWidget(self.tabs, 1)
        body.addWidget(self.result_panel, 1)
        root.addLayout(body)

        disc = QLabel("⚠ Estimasi berbasis korelasi visual, bukan pengukuran medis. "
                      "Dataset (mugshot) punya bias demografis. MAE model ±3 poin BMI.")
        disc.setWordWrap(True); disc.setStyleSheet("color:#F59E0B; font-size:11px;")
        root.addWidget(disc)

    def on_tab_change(self, idx):
        if self.tabs.tabText(idx) != "Webcam":
            self.webcam_tab._stop()
        self.result_panel.clear()

    def closeEvent(self, e):
        self.webcam_tab._stop(); e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = Face2BMIApp(); win.show()
    sys.exit(app.exec_())