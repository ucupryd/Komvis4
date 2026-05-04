import os
import sys
from typing import Dict

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from detector_benchmark import DetectorBenchmark
from robust_matcher import RobustMatcher
from object_recognizer import ObjectRecognizer
from image_retriever import ImageRetriever
from utils.io_utils import load_image, ensure_dir


APP_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = ensure_dir(os.path.join(APP_DIR, "results"))
DATA_DIR = ensure_dir(os.path.join(APP_DIR, "data"))
TEMPLATE_DIR = ensure_dir(os.path.join(DATA_DIR, "templates"))
DATABASE_DIR = ensure_dir(os.path.join(DATA_DIR, "database"))
QUERY_DIR = ensure_dir(os.path.join(DATA_DIR, "query"))


def _make_demo_image(seed: int, label: str, size=(640, 480)):
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.full((h, w, 3), (30, 30, 30), dtype=np.uint8)

    for i in range(5):
        x1 = int(rng.integers(40, w - 200))
        y1 = int(rng.integers(40, h - 200))
        x2 = x1 + int(rng.integers(60, 220))
        y2 = y1 + int(rng.integers(60, 220))
        color = (int(rng.integers(60, 220)), int(rng.integers(60, 220)), int(rng.integers(60, 220)))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    for i in range(4):
        cx = int(rng.integers(80, w - 80))
        cy = int(rng.integers(80, h - 80))
        r = int(rng.integers(30, 90))
        color = (int(rng.integers(80, 240)), int(rng.integers(80, 240)), int(rng.integers(80, 240)))
        cv2.circle(img, (cx, cy), r, color, 2)

    pts = np.array([
        [int(w * 0.15), int(h * 0.65)],
        [int(w * 0.35), int(h * 0.85)],
        [int(w * 0.55), int(h * 0.70)],
    ], dtype=np.int32)
    cv2.polylines(img, [pts], True, (180, 180, 60), 2)

    cv2.putText(img, label, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
    noise = rng.integers(0, 12, size=img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def ensure_sample_data():
    if any(os.scandir(DATABASE_DIR)):
        return

    for idx in range(1, 11):
        img = _make_demo_image(idx, f"sample_{idx}")
        cv2.imwrite(os.path.join(DATABASE_DIR, f"sample_{idx}.jpg"), img)

    for idx in range(1, 4):
        img = _make_demo_image(100 + idx, f"template_{idx}", size=(480, 360))
        cv2.imwrite(os.path.join(TEMPLATE_DIR, f"template_{idx}.jpg"), img)

    for idx in range(1, 4):
        img = _make_demo_image(200 + idx, f"query_{idx}")
        cv2.imwrite(os.path.join(QUERY_DIR, f"query_{idx}.jpg"), img)


def cv_to_pixmap(image_bgr, max_size=(640, 360)):
    if image_bgr is None:
        return QtGui.QPixmap()
    if len(image_bgr.shape) == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    pix = QtGui.QPixmap.fromImage(qimg)
    if max_size:
        pix = pix.scaled(max_size[0], max_size[1], QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    return pix


class Worker(QtCore.QThread):
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class FeatureMatchApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FeatureMatch Vision App")
        self.resize(1200, 800)

        ensure_sample_data()

        self.benchmark = DetectorBenchmark({
            "Harris": "Harris",
            "Shi-Tomasi": "Shi-Tomasi",
            "SIFT": "SIFT",
            "ORB": "ORB",
            "AKAZE": "AKAZE",
            "FAST": "FAST",
            "BRISK": "BRISK",
        })
        self.retriever = ImageRetriever(detector="ORB")
        self.retriever_folder = None

        self._workers = []

        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)

        self._build_benchmark_tab()
        self._build_matching_tab()
        self._build_recognition_tab()
        self._build_retrieval_tab()

        self.statusBar().showMessage("Ready")

    def _build_benchmark_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)

        row = QtWidgets.QHBoxLayout()
        self.bench_path = QtWidgets.QLineEdit()
        btn_browse = QtWidgets.QPushButton("Browse Image")
        btn_run = QtWidgets.QPushButton("Run Benchmark")
        row.addWidget(self.bench_path)
        row.addWidget(btn_browse)
        row.addWidget(btn_run)
        layout.addLayout(row)

        self.bench_table = QtWidgets.QTableWidget(0, 4)
        self.bench_table.setHorizontalHeaderLabels(["Detector", "Keypoints", "Time (ms)", "Descriptor"])
        self.bench_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        layout.addWidget(self.bench_table)

        img_row = QtWidgets.QHBoxLayout()
        self.bench_img = QtWidgets.QLabel("Keypoints Preview")
        self.bench_img.setAlignment(QtCore.Qt.AlignCenter)
        self.bench_chart = QtWidgets.QLabel("Metrics Chart")
        self.bench_chart.setAlignment(QtCore.Qt.AlignCenter)
        img_row.addWidget(self.bench_img)
        img_row.addWidget(self.bench_chart)
        layout.addLayout(img_row)

        btn_browse.clicked.connect(lambda: self._pick_image(self.bench_path))
        btn_run.clicked.connect(self._run_benchmark)

        default_bench = os.path.join(DATABASE_DIR, "sample_1.jpg")
        if os.path.isfile(default_bench):
            self.bench_path.setText(default_bench)

        self.tabs.addTab(tab, "Benchmark")

    def _build_matching_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)

        row1 = QtWidgets.QHBoxLayout()
        self.match_path1 = QtWidgets.QLineEdit()
        self.match_path2 = QtWidgets.QLineEdit()
        btn_browse1 = QtWidgets.QPushButton("Browse Image 1")
        btn_browse2 = QtWidgets.QPushButton("Browse Image 2")
        row1.addWidget(self.match_path1)
        row1.addWidget(btn_browse1)
        row1.addWidget(self.match_path2)
        row1.addWidget(btn_browse2)
        layout.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.match_detector = QtWidgets.QComboBox()
        self.match_detector.addItems(["SIFT", "ORB", "AKAZE", "BRISK"])
        self.match_matcher = QtWidgets.QComboBox()
        self.match_matcher.addItems(["FLANN", "BF"])
        self.match_ratio = QtWidgets.QDoubleSpinBox()
        self.match_ratio.setRange(0.1, 0.95)
        self.match_ratio.setSingleStep(0.05)
        self.match_ratio.setValue(0.75)
        self.match_ransac = QtWidgets.QDoubleSpinBox()
        self.match_ransac.setRange(1.0, 10.0)
        self.match_ransac.setSingleStep(0.5)
        self.match_ransac.setValue(5.0)
        btn_run = QtWidgets.QPushButton("Run Matching")

        row2.addWidget(QtWidgets.QLabel("Detector"))
        row2.addWidget(self.match_detector)
        row2.addWidget(QtWidgets.QLabel("Matcher"))
        row2.addWidget(self.match_matcher)
        row2.addWidget(QtWidgets.QLabel("Ratio"))
        row2.addWidget(self.match_ratio)
        row2.addWidget(QtWidgets.QLabel("RANSAC"))
        row2.addWidget(self.match_ransac)
        row2.addWidget(btn_run)
        layout.addLayout(row2)

        self.match_log = QtWidgets.QTextEdit()
        self.match_log.setReadOnly(True)
        layout.addWidget(self.match_log)

        self.match_img = QtWidgets.QLabel("Matching Preview")
        self.match_img.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.match_img)

        btn_browse1.clicked.connect(lambda: self._pick_image(self.match_path1))
        btn_browse2.clicked.connect(lambda: self._pick_image(self.match_path2))
        btn_run.clicked.connect(self._run_matching)

        default_1 = os.path.join(DATABASE_DIR, "sample_1.jpg")
        default_2 = os.path.join(DATABASE_DIR, "sample_2.jpg")
        if os.path.isfile(default_1):
            self.match_path1.setText(default_1)
        if os.path.isfile(default_2):
            self.match_path2.setText(default_2)

        self.tabs.addTab(tab, "Matching")

    def _build_recognition_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)

        row1 = QtWidgets.QHBoxLayout()
        self.rec_templates = QtWidgets.QLineEdit()
        btn_tpl = QtWidgets.QPushButton("Browse Templates Folder")
        self.rec_scene = QtWidgets.QLineEdit()
        btn_scene = QtWidgets.QPushButton("Browse Scene Image")
        btn_run = QtWidgets.QPushButton("Run Recognition")
        row1.addWidget(self.rec_templates)
        row1.addWidget(btn_tpl)
        row1.addWidget(self.rec_scene)
        row1.addWidget(btn_scene)
        row1.addWidget(btn_run)
        layout.addLayout(row1)

        self.rec_log = QtWidgets.QTextEdit()
        self.rec_log.setReadOnly(True)
        layout.addWidget(self.rec_log)

        self.rec_img = QtWidgets.QLabel("Recognition Preview")
        self.rec_img.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.rec_img)

        btn_tpl.clicked.connect(lambda: self._pick_folder(self.rec_templates))
        btn_scene.clicked.connect(lambda: self._pick_image(self.rec_scene))
        btn_run.clicked.connect(self._run_recognition)

        if os.path.isdir(TEMPLATE_DIR):
            self.rec_templates.setText(TEMPLATE_DIR)
        default_scene = os.path.join(QUERY_DIR, "query_1.jpg")
        if os.path.isfile(default_scene):
            self.rec_scene.setText(default_scene)

        self.tabs.addTab(tab, "Recognition")

    def _build_retrieval_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)

        row1 = QtWidgets.QHBoxLayout()
        self.ret_database = QtWidgets.QLineEdit()
        btn_db = QtWidgets.QPushButton("Browse Database Folder")
        self.ret_query = QtWidgets.QLineEdit()
        btn_query = QtWidgets.QPushButton("Browse Query Image")
        row1.addWidget(self.ret_database)
        row1.addWidget(btn_db)
        row1.addWidget(self.ret_query)
        row1.addWidget(btn_query)
        layout.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.ret_topk = QtWidgets.QSpinBox()
        self.ret_topk.setRange(1, 10)
        self.ret_topk.setValue(5)
        btn_run = QtWidgets.QPushButton("Run Retrieval")
        row2.addWidget(QtWidgets.QLabel("Top-K"))
        row2.addWidget(self.ret_topk)
        row2.addWidget(btn_run)
        layout.addLayout(row2)

        self.ret_log = QtWidgets.QTextEdit()
        self.ret_log.setReadOnly(True)
        layout.addWidget(self.ret_log)

        self.ret_img = QtWidgets.QLabel("Retrieval Preview")
        self.ret_img.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.ret_img)

        btn_db.clicked.connect(lambda: self._pick_folder(self.ret_database))
        btn_query.clicked.connect(lambda: self._pick_image(self.ret_query))
        btn_run.clicked.connect(self._run_retrieval)

        if os.path.isdir(DATABASE_DIR):
            self.ret_database.setText(DATABASE_DIR)
        default_query = os.path.join(QUERY_DIR, "query_1.jpg")
        if os.path.isfile(default_query):
            self.ret_query.setText(default_query)

        self.tabs.addTab(tab, "Retrieval")

    def _pick_image(self, target: QtWidgets.QLineEdit):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select Image", APP_DIR, "Images (*.jpg *.png *.jpeg *.bmp)")
        if path:
            target.setText(path)

    def _pick_folder(self, target: QtWidgets.QLineEdit):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder", APP_DIR)
        if path:
            target.setText(path)

    def _run_benchmark(self):
        path = self.bench_path.text().strip()
        if not path:
            self._show_error("Pick an image first")
            return

        def task():
            img = load_image(path, color=True)
            results = self.benchmark.compare_all(img)
            vis = self.benchmark.visualize_keypoints(img, results)
            chart_path = os.path.join(RESULTS_DIR, "benchmark_metrics.png")
            chart = self.benchmark.plot_metrics(results, out_path=chart_path)
            return img, results, vis, chart

        worker = Worker(task)
        worker.finished.connect(self._on_benchmark_done)
        worker.failed.connect(self._show_error)
        self._workers.append(worker)
        worker.start()
        self.statusBar().showMessage("Benchmark running...")

    def _on_benchmark_done(self, payload):
        _img, results, vis, chart = payload
        self.bench_table.setRowCount(0)
        for res in results:
            row = self.bench_table.rowCount()
            self.bench_table.insertRow(row)
            self.bench_table.setItem(row, 0, QtWidgets.QTableWidgetItem(res["name"]))
            self.bench_table.setItem(row, 1, QtWidgets.QTableWidgetItem(str(res["n_keypoints"])))
            self.bench_table.setItem(row, 2, QtWidgets.QTableWidgetItem(f"{res['time_ms']:.2f}"))
            self.bench_table.setItem(row, 3, QtWidgets.QTableWidgetItem(res["descriptor"]))

        self.bench_img.setPixmap(cv_to_pixmap(vis, max_size=(560, 360)))
        self.bench_chart.setPixmap(cv_to_pixmap(chart, max_size=(560, 360)))
        self.statusBar().showMessage("Benchmark done")

    def _run_matching(self):
        path1 = self.match_path1.text().strip()
        path2 = self.match_path2.text().strip()
        if not path1 or not path2:
            self._show_error("Pick two images first")
            return

        detector = self.match_detector.currentText()
        matcher = self.match_matcher.currentText()
        ratio = float(self.match_ratio.value())
        ransac = float(self.match_ransac.value())

        def task():
            img1 = load_image(path1, color=True)
            img2 = load_image(path2, color=True)
            rm = RobustMatcher(detector=detector, matcher=matcher, ratio=ratio, ransac_thresh=ransac)
            result = rm.run(img1, img2)
            vis = rm.visualize(img1, img2, result["kp1"], result["kp2"], result["matches"], result["mask"])
            return result, vis

        worker = Worker(task)
        worker.finished.connect(self._on_matching_done)
        worker.failed.connect(self._show_error)
        self._workers.append(worker)
        worker.start()
        self.statusBar().showMessage("Matching running...")

    def _on_matching_done(self, payload):
        result, vis = payload
        msg = (
            f"Keypoints: img1={len(result['kp1'])}, img2={len(result['kp2'])}\n"
            f"Matches after ratio test: {len(result['matches'])}\n"
            f"Inliers after RANSAC: {result['inliers']}\n"
            f"Time detect: {result['time_detect_ms']:.2f} ms\n"
            f"Time match: {result['time_match_ms']:.2f} ms"
        )
        self.match_log.setPlainText(msg)
        self.match_img.setPixmap(cv_to_pixmap(vis, max_size=(900, 360)))
        self.statusBar().showMessage("Matching done")

    def _run_recognition(self):
        templates_dir = self.rec_templates.text().strip()
        scene_path = self.rec_scene.text().strip()
        if not templates_dir or not scene_path:
            self._show_error("Pick templates folder and scene image")
            return

        def task():
            img_scene = load_image(scene_path, color=True)
            rm = RobustMatcher(detector="SIFT", matcher="FLANN", ratio=0.75, ransac_thresh=5.0)
            recog = ObjectRecognizer(templates_dir, rm)
            recog.load_templates()
            detections = recog.recognize(img_scene)
            vis = recog.draw_detections(img_scene, detections)
            return detections, vis

        worker = Worker(task)
        worker.finished.connect(self._on_recognition_done)
        worker.failed.connect(self._show_error)
        self._workers.append(worker)
        worker.start()
        self.statusBar().showMessage("Recognition running...")

    def _on_recognition_done(self, payload):
        detections, vis = payload
        lines = ["Detected objects:"]
        for idx, det in enumerate(detections, 1):
            status = "OK" if det["detected"] else "REJECTED"
            lines.append(
                f"[{idx}] {det['name']} - score={det['confidence']:.2f} - inliers={det['inliers']} ({status})"
            )
        self.rec_log.setPlainText("\n".join(lines))
        self.rec_img.setPixmap(cv_to_pixmap(vis, max_size=(900, 360)))
        self.statusBar().showMessage("Recognition done")

    def _run_retrieval(self):
        db_dir = self.ret_database.text().strip()
        query_path = self.ret_query.text().strip()
        if not db_dir or not query_path:
            self._show_error("Pick database folder and query image")
            return

        top_k = int(self.ret_topk.value())

        def task():
            if self.retriever_folder != db_dir:
                build_info = self.retriever.build_index(db_dir)
                self.retriever_folder = db_dir
            else:
                build_info = {"count": len(self.retriever.index), "time_ms": 0.0}
            query_img = load_image(query_path, color=True)
            results = self.retriever.query(query_img, top_k=top_k)
            vis = self.retriever.visualize_results(query_img, results)
            return build_info, results, vis

        worker = Worker(task)
        worker.finished.connect(self._on_retrieval_done)
        worker.failed.connect(self._show_error)
        self._workers.append(worker)
        worker.start()
        self.statusBar().showMessage("Retrieval running...")

    def _on_retrieval_done(self, payload):
        build_info, results, vis = payload
        lines = [f"Index: {build_info['count']} images | build {build_info['time_ms']:.1f} ms"]
        for i, item in enumerate(results, 1):
            lines.append(f"#{i} {item['entry']['name']} - score={item['score']} ratio={item['ratio']:.2f}")
        self.ret_log.setPlainText("\n".join(lines))
        self.ret_img.setPixmap(cv_to_pixmap(vis, max_size=(900, 360)))
        self.statusBar().showMessage("Retrieval done")

    def _show_error(self, message: str):
        QtWidgets.QMessageBox.critical(self, "Error", message)
        self.statusBar().showMessage("Error")


def main():
    np.random.seed(42)
    cv2.setRNGSeed(42)

    app = QtWidgets.QApplication(sys.argv)
    win = FeatureMatchApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
