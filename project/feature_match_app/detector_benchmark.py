import time
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.visualization import draw_keypoints, stack_images


class DetectorBenchmark:
    def __init__(self, detectors: Dict[str, str]):
        self.detectors = detectors

    def _detect_harris(self, gray):
        gray_f = np.float32(gray)
        resp = cv2.cornerHarris(gray_f, 2, 3, 0.04)
        resp = cv2.dilate(resp, None)
        threshold = 0.01 * resp.max()
        ys, xs = np.where(resp > threshold)
        kps = [cv2.KeyPoint(float(x), float(y), 3) for y, x in zip(ys, xs)]
        avg_resp = float(resp[resp > threshold].mean()) if len(ys) > 0 else 0.0
        return kps, None, avg_resp

    def _detect_shi_tomasi(self, gray):
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=5)
        kps = []
        if corners is not None:
            for pt in corners:
                x, y = pt.ravel()
                kps.append(cv2.KeyPoint(float(x), float(y), 3))
        avg_resp = 0.0
        return kps, None, avg_resp

    def _detect_keypoint(self, gray, name: str):
        if name == "SIFT":
            det = cv2.SIFT_create()
        elif name == "ORB":
            det = cv2.ORB_create(nfeatures=1000)
        elif name == "AKAZE":
            det = cv2.AKAZE_create()
        elif name == "FAST":
            det = cv2.FastFeatureDetector_create(threshold=15, nonmaxSuppression=True)
        elif name == "BRISK":
            det = cv2.BRISK_create()
        else:
            det = cv2.SIFT_create()

        if name == "FAST":
            kps = det.detect(gray, None)
            desc = None
        else:
            kps, desc = det.detectAndCompute(gray, None)
        avg_resp = float(np.mean([kp.response for kp in kps])) if kps else 0.0
        return kps, desc, avg_resp

    def run_detector(self, name: str, image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()

        if name == "Harris":
            kps, desc, avg_resp = self._detect_harris(gray)
        elif name == "Shi-Tomasi":
            kps, desc, avg_resp = self._detect_shi_tomasi(gray)
        else:
            kps, desc, avg_resp = self._detect_keypoint(gray, name)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        desc_info = "-" if desc is None else f"{desc.shape[1]}-D"

        return {
            "name": name,
            "keypoints": kps,
            "n_keypoints": len(kps),
            "time_ms": elapsed_ms,
            "descriptor": desc_info,
            "avg_response": avg_resp,
        }

    def compare_all(self, image_bgr) -> List[Dict]:
        results = []
        for name in self.detectors.keys():
            results.append(self.run_detector(name, image_bgr))
        return results

    def visualize_keypoints(self, image_bgr, results: List[Dict]):
        images = []
        for res in results:
            rich = res["name"] in ("SIFT", "ORB", "AKAZE", "BRISK")
            vis = draw_keypoints(image_bgr, res["keypoints"], rich=rich)
            images.append(vis)
        return stack_images(images, cols=3)

    def plot_metrics(self, results: List[Dict], out_path: str = None):
        names = [r["name"] for r in results]
        n_kp = [r["n_keypoints"] for r in results]
        times = [r["time_ms"] for r in results]
        resp = [r["avg_response"] for r in results]

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].bar(names, n_kp, color="#3b82f6")
        axes[0].set_title("Keypoints")
        axes[0].tick_params(axis="x", rotation=45)

        axes[1].bar(names, times, color="#10b981")
        axes[1].set_title("Time (ms)")
        axes[1].tick_params(axis="x", rotation=45)

        axes[2].bar(names, resp, color="#f59e0b")
        axes[2].set_title("Avg Response")
        axes[2].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        if out_path:
            fig.savefig(out_path, dpi=150)
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        plt.close(fig)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
