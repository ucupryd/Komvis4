import os
import pickle
import time
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

from utils.io_utils import list_images, load_image
from utils.visualization import stack_images


class ImageRetriever:
    def __init__(self, detector: str = "ORB"):
        self.detector_name = detector
        self.detector = self._create_detector()
        self.index = []

    def _create_detector(self):
        if self.detector_name == "SIFT":
            return cv2.SIFT_create()
        return cv2.ORB_create(nfeatures=1000)

    def build_index(self, database_folder: str) -> Dict:
        t0 = time.perf_counter()
        self.index = []
        for path in list_images(database_folder):
            img = load_image(path, color=True)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kp, des = self.detector.detectAndCompute(gray, None)
            if des is None:
                continue
            self.index.append({
                "path": path,
                "name": os.path.basename(path),
                "image": img,
                "keypoints": kp,
                "des": des,
            })
        elapsed = (time.perf_counter() - t0) * 1000
        return {"count": len(self.index), "time_ms": elapsed}

    def query(self, query_image_bgr, top_k: int = 5, ratio: float = 0.75):
        gray = cv2.cvtColor(query_image_bgr, cv2.COLOR_BGR2GRAY)
        q_kp, q_des = self.detector.detectAndCompute(gray, None)
        if q_des is None:
            return []

        norm = cv2.NORM_L2 if self.detector_name == "SIFT" else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm, crossCheck=False)

        scored = []
        for entry in self.index:
            des = entry["des"]
            if des is None:
                continue
            try:
                pairs = matcher.knnMatch(q_des, des, k=2)
            except cv2.error:
                continue
            good = []
            for pair in pairs:
                if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                    good.append(pair[0])
            scored.append({
                "entry": entry,
                "score": len(good),
                "ratio": len(good) / max(len(pairs), 1),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def save_index(self, path: str) -> None:
        payload = [{
            "path": e["path"],
            "name": e["name"],
            "des": e["des"],
        } for e in self.index]
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load_index(self, path: str) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.index = []
        for e in payload:
            img = load_image(e["path"], color=True)
            self.index.append({
                "path": e["path"],
                "name": e["name"],
                "image": img,
                "keypoints": None,
                "des": e["des"],
            })

    def precision_at_k(self, results: List[Dict], query_label: str, labeler: Callable[[str], str], k: int):
        if k <= 0:
            return 0.0
        hits = 0
        for item in results[:k]:
            name = item["entry"]["name"]
            if labeler(name) == query_label:
                hits += 1
        return hits / k

    def visualize_results(self, query_image_bgr, results: List[Dict]):
        imgs = [query_image_bgr]
        for item in results:
            imgs.append(item["entry"]["image"])
        return stack_images(imgs, cols=min(len(imgs), 3))
