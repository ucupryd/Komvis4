import os
import time
from typing import Dict, List

import cv2
import numpy as np

from robust_matcher import RobustMatcher
from utils.io_utils import list_images, load_image


class ObjectRecognizer:
    def __init__(self, templates_dir: str, matcher: RobustMatcher):
        self.templates_dir = templates_dir
        self.matcher = matcher
        self.templates = []

    def load_templates(self) -> None:
        self.templates = []
        for path in list_images(self.templates_dir):
            name = os.path.splitext(os.path.basename(path))[0]
            img = load_image(path, color=True)
            kp, des = self.matcher.detect_and_compute(img)
            self.templates.append({
                "name": name,
                "path": path,
                "image": img,
                "kp": kp,
                "des": des,
            })

    def add_template(self, name: str, image_path: str) -> None:
        img = load_image(image_path, color=True)
        kp, des = self.matcher.detect_and_compute(img)
        self.templates.append({
            "name": name,
            "path": image_path,
            "image": img,
            "kp": kp,
            "des": des,
        })

    def recognize(self, scene_image_bgr, min_inliers: int = 8) -> List[Dict]:
        results = []
        scene_kp, scene_des = self.matcher.detect_and_compute(scene_image_bgr)

        for tmpl in self.templates:
            t0 = time.perf_counter()
            matches = self.matcher.match(tmpl["des"], scene_des)
            H, mask, inliers = self.matcher.verify_geometry(tmpl["kp"], scene_kp, matches)
            elapsed = (time.perf_counter() - t0) * 1000

            detection = {
                "name": tmpl["name"],
                "matches": len(matches),
                "inliers": inliers,
                "confidence": 0.0,
                "H": H,
                "mask": mask,
                "corners": None,
                "time_ms": elapsed,
                "detected": False,
            }

            if H is not None and mask is not None and inliers >= min_inliers:
                h, w = tmpl["image"].shape[:2]
                corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
                corners_scene = cv2.perspectiveTransform(corners, H)
                detection["corners"] = corners_scene
                detection["detected"] = True

            if len(matches) > 0:
                detection["confidence"] = inliers / max(len(matches), 1)

            results.append(detection)

        return results

    def draw_detections(self, scene_image_bgr, detections: List[Dict]):
        vis = scene_image_bgr.copy()
        for det in detections:
            if not det["detected"] or det["corners"] is None:
                continue
            corners = np.int32(det["corners"])
            cv2.polylines(vis, [corners], True, (0, 255, 0), 3)
            label = f"{det['name']} ({det['confidence']:.2f})"
            x = int(np.mean(corners[:, 0, 0]))
            y = int(np.min(corners[:, 0, 1])) - 10
            y = max(y, 20)
            cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return vis
