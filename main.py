
import sys
import cv2
import numpy as np
from PyQt5 import QtWidgets, QtGui, QtCore
from PyQt5.QtWidgets import (
    QMainWindow, QApplication, QWidget, QLabel, QPushButton,
    QRadioButton, QLineEdit, QGroupBox, QFileDialog, QMessageBox,
    QHBoxLayout, QVBoxLayout
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt


# ─────────────────────────────────────────────────────────────────────────────
class DesignWindow(QMainWindow):
    """Fenêtre principale de l'application de détection des contours."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TP3 - Détection des Contours")
        self.resize(1200, 760)

        self.gray_image         = None   # image en niveaux de gris
        self.gradient_magnitude = None   # magnitude du gradient (float64)

        self._build_ui()
        self._connect_signals()

    # ═════════════════════════════════════════════════════════════════════════
    # Construction de l'interface
    # ═════════════════════════════════════════════════════════════════════════

    def _img_label(self, w=200, h=180) -> QLabel:
        """Crée un QLabel encadré servant de zone d'affichage image."""
        lbl = QLabel()
        lbl.setFrameShape(QLabel.Box)
        lbl.setMinimumSize(w, h)
        lbl.setScaledContents(True)
        lbl.setAlignment(Qt.AlignCenter)
        return lbl

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # ── Bloc 1 : dérivée première ─────────────────────────────────────
        gb1 = QGroupBox("Contours à partir de la dérivée première")
        h1  = QHBoxLayout(gb1)

        # Col A – image gris
        colA = QVBoxLayout()
        colA.addWidget(QLabel("<b>Image en niveaux de gris</b>", alignment=Qt.AlignHCenter))
        self.btn_browse = QPushButton("Parcourir")
        colA.addWidget(self.btn_browse)
        self.lbl_gray_img = self._img_label()
        colA.addWidget(self.lbl_gray_img)
        h1.addLayout(colA)

        # Col B – filtres
        gb_filters = QGroupBox("Filtres Prewitt/Sobel")
        vb = QVBoxLayout(gb_filters)
        self.radio_prewitt = QRadioButton("Filtre Prewitt")
        self.radio_sobel   = QRadioButton("Filtre Sobel")
        self.radio_sobel.setChecked(True)
        vb.addWidget(self.radio_prewitt)
        vb.addWidget(self.radio_sobel)
        self.btn_validate_filter = QPushButton("Valider")
        vb.addWidget(self.btn_validate_filter)
        h1.addWidget(gb_filters)

        # Col C – image contours
        colC = QVBoxLayout()
        colC.addWidget(QLabel("<b>Image Contours</b>", alignment=Qt.AlignHCenter))
        self.lbl_filtered_img = self._img_label()
        colC.addWidget(self.lbl_filtered_img)
        h1.addLayout(colC)

        # Col D – seuillage
        gb_thresh = QGroupBox("Seuillage (à partir du Gradient)")
        vt = QVBoxLayout(gb_thresh)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Seuil 1"))
        self.txt_seuil1 = QLineEdit("37")
        r1.addWidget(self.txt_seuil1)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Seuil 2"))
        self.txt_seuil2 = QLineEdit("255")
        r2.addWidget(self.txt_seuil2)
        vt.addLayout(r1)
        vt.addLayout(r2)
        self.btn_validate_thresh = QPushButton("Valider")
        vt.addWidget(self.btn_validate_thresh)
        h1.addWidget(gb_thresh)

        # Col E – image segmentée
        colE = QVBoxLayout()
        colE.addWidget(QLabel("<b>Image segmentée</b>", alignment=Qt.AlignHCenter))
        self.lbl_segmented_img = self._img_label()
        colE.addWidget(self.lbl_segmented_img)
        h1.addLayout(colE)

        root.addWidget(gb1)

        # ── Bloc 2 : dérivée seconde ──────────────────────────────────────
        gb2 = QGroupBox("Contours à partir de la dérivée seconde")
        h2  = QHBoxLayout(gb2)

        for title, img_attr, btn_attr, btn_text in [
            ("Laplacien",  "lbl_laplacien_img", "btn_laplacien", "Appliquer le Laplacien"),
            ("LoG",        "lbl_log_img",        "btn_log",        "Appliquer le LoG"),
            ("Canny",      "lbl_canny_img",      "btn_canny",      "Appliquer le Canny"),
        ]:
            col = QVBoxLayout()
            col.addWidget(QLabel(f"<b>{title}</b>", alignment=Qt.AlignHCenter))
            img_lbl = self._img_label(280, 210)
            setattr(self, img_attr, img_lbl)
            col.addWidget(img_lbl)
            btn = QPushButton(btn_text)
            setattr(self, btn_attr, btn)
            col.addWidget(btn)
            h2.addLayout(col)

        root.addWidget(gb2)

    def _connect_signals(self):
        self.btn_browse.clicked.connect(self.get_image)
        self.btn_validate_filter.clicked.connect(self.apply_first_derivative)
        self.btn_validate_thresh.clicked.connect(self.compute_gradient_edges)
        self.btn_laplacien.clicked.connect(self.apply_laplacian)
        self.btn_log.clicked.connect(self.apply_log)
        self.btn_canny.clicked.connect(self.apply_canny)

    # ═════════════════════════════════════════════════════════════════════════
    # Utilitaires
    # ═════════════════════════════════════════════════════════════════════════

    def cvToPixmap(self, img: np.ndarray) -> QPixmap:
        """Convertit une image OpenCV en QPixmap."""
        if len(img.shape) == 2:
            h, w = img.shape
            q_img = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            q_img = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
        return QPixmap.fromImage(q_img)

    def makeFigure(self, widget: QLabel, img: np.ndarray):
        """Affiche une image OpenCV dans un QLabel."""
        widget.setPixmap(
            self.cvToPixmap(img).scaled(
                widget.width(), widget.height(), Qt.KeepAspectRatio
            )
        )

    def _check_image(self) -> bool:
        if self.gray_image is None:
            QMessageBox.warning(self, "Avertissement",
                                "Veuillez d'abord charger une image via « Parcourir ».")
            return False
        return True

    # ═════════════════════════════════════════════════════════════════════════
    # 3.1 – Chargement de l'image
    # ═════════════════════════════════════════════════════════════════════════

    def get_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Sélectionner une image", "",
            "Images (*.jpg *.jpeg *.png)"
        )
        if not path:
            return
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            QMessageBox.critical(self, "Erreur", "Impossible de charger l'image.")
            return
        self.gray_image         = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        self.gradient_magnitude = None
        self.makeFigure(self.lbl_gray_img, self.gray_image)

    # ═════════════════════════════════════════════════════════════════════════
    # 3.2 – Dérivée première (Prewitt / Sobel)
    # ═════════════════════════════════════════════════════════════════════════

    def apply_first_derivative(self):
        if not self._check_image():
            return

        if self.radio_prewitt.isChecked():
            Hx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
            Hy = np.array([[-1,-1,-1], [ 0, 0, 0], [ 1, 1, 1]], dtype=np.float64)
        else:
            Hx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
            Hy = np.array([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]], dtype=np.float64)

        gx = cv2.filter2D(self.gray_image, cv2.CV_64F, Hx)
        gy = cv2.filter2D(self.gray_image, cv2.CV_64F, Hy)
        self.gradient_magnitude = np.sqrt(gx**2 + gy**2)

        display = cv2.normalize(
            self.gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        self.makeFigure(self.lbl_filtered_img, display)

    # ═════════════════════════════════════════════════════════════════════════
    # 3.3 – Seuillage du gradient
    # ═════════════════════════════════════════════════════════════════════════

    def compute_gradient_edges(self):
        if not self._check_image():
            return
        if self.gradient_magnitude is None:
            self.apply_first_derivative()

        mag = cv2.normalize(
            self.gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        try:
            s1 = int(self.txt_seuil1.text())
        except ValueError:
            s1 = 37
        try:
            s2 = int(self.txt_seuil2.text())
        except ValueError:
            s2 = 255

        if s1 > s2:
            s1, s2 = s2, s1

        _, binarised = cv2.threshold(mag, s1, s2, cv2.THRESH_BINARY)
        self.makeFigure(self.lbl_segmented_img, binarised)

    # ═════════════════════════════════════════════════════════════════════════
    # 3.4 – Dérivée seconde : Laplacien / LoG / Canny
    # ═════════════════════════════════════════════════════════════════════════

    def apply_laplacian(self):
        if not self._check_image():
            return
        result = cv2.convertScaleAbs(cv2.Laplacian(self.gray_image, cv2.CV_64F))
        self.makeFigure(self.lbl_laplacien_img, result)

    def apply_log(self):
        if not self._check_image():
            return
        blur   = cv2.GaussianBlur(self.gray_image, (5, 5), 0)
        result = cv2.convertScaleAbs(cv2.Laplacian(blur, cv2.CV_64F))
        self.makeFigure(self.lbl_log_img, result)

    def apply_canny(self):
        if not self._check_image():
            return
        result = cv2.Canny(self.gray_image, 100, 200)
        self.makeFigure(self.lbl_canny_img, result)


# ── Point d'entrée ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())
