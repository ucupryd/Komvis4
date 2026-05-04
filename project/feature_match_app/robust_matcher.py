import time
from typing import List, Tuple

import cv2
import numpy as np

from utils.visualization import draw_keypoints, draw_matches_inlier_outlier, stack_images


class RobustMatcher:
    def __init__(self, detector: str = "SIFT", matcher: str = "FLANN", ratio: float = 0.75, ransac_thresh: float = 5.0):
        self.detector = detector
        self.matcher = matcher
        self.ratio = ratio
        self.ransac_thresh = ransac_thresh

    def _create_detector(self):
        if self.detector == "SIFT":
            return cv2.SIFT_create()
        if self.detector == "ORB":
            return cv2.ORB_create(nfeatures=1000)
        if self.detector == "AKAZE":
            return cv2.AKAZE_create()
        if self.detector == "BRISK":
            return cv2.BRISK_create()
        return cv2.SIFT_create()

    def detect_and_compute(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        det = self._create_detector()
        return det.detectAndCompute(gray, None)

    def _create_matcher(self):
        if self.matcher == "FLANN":
            if self.detector == "SIFT":
                index_params = dict(algorithm=1, trees=5)
            else:
                index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
            search_params = dict(checks=50)
            return cv2.FlannBasedMatcher(index_params, search_params)
        norm = cv2.NORM_L2 if self.detector == "SIFT" else cv2.NORM_HAMMING
        return cv2.BFMatcher(norm, crossCheck=False)

    def match(self, des1, des2) -> List[cv2.DMatch]:
        if des1 is None or des2 is None:
            return []
        matcher = self._create_matcher()

        if self.detector != "SIFT":
            des1 = np.uint8(des1)
            des2 = np.uint8(des2)

        try:
            pairs = matcher.knnMatch(des1, des2, k=2)
        except cv2.error:
            return []

        good = []
        for pair in pairs:
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance < self.ratio * n.distance:
                good.append(m)
        return good

    def verify_geometry(self, kp1, kp2, matches: List[cv2.DMatch]):
        if len(matches) < 4:
            return None, None, 0
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_thresh)
        if mask is None:
            return H, None, 0
        inliers = int(mask.sum())
        return H, mask.ravel().tolist(), inliers

    def visualize(self, img1, img2, kp1, kp2, matches: List[cv2.DMatch], mask=None):
        vis1 = draw_keypoints(img1, kp1, rich=True)
        vis2 = draw_keypoints(img2, kp2, rich=True)
        vis_match = draw_matches_inlier_outlier(img1, img2, kp1, kp2, matches, mask)
        return stack_images([vis1, vis2, vis_match], cols=3)

    def run(self, img1, img2):
        t0 = time.perf_counter()
        kp1, des1 = self.detect_and_compute(img1)
        kp2, des2 = self.detect_and_compute(img2)
        t_det = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        matches = self.match(des1, des2)
        t_match = (time.perf_counter() - t1) * 1000

        H, mask, inliers = self.verify_geometry(kp1, kp2, matches)

        return {
            "kp1": kp1,
            "kp2": kp2,
            "matches": matches,
            "H": H,
            "mask": mask,
            "inliers": inliers,
            "time_detect_ms": t_det,
            "time_match_ms": t_match,
        }
