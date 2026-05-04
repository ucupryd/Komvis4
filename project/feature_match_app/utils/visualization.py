from typing import Iterable, List, Tuple

import cv2
import numpy as np


def draw_keypoints(image_bgr, keypoints, rich: bool = False, color=(0, 255, 0)):
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS if rich else cv2.DRAW_MATCHES_FLAGS_DEFAULT
    return cv2.drawKeypoints(image_bgr, keypoints, None, color=color, flags=flags)


def stack_images(images: Iterable, cols: int = 3, pad: int = 8, bg_color=(25, 25, 25)):
    images = [img for img in images if img is not None]
    if not images:
        return None

    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]
    max_h = max(heights)
    max_w = max(widths)

    rows = (len(images) + cols - 1) // cols
    canvas_h = rows * max_h + pad * (rows + 1)
    canvas_w = cols * max_w + pad * (cols + 1)

    canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)

    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        y = pad + r * (max_h + pad)
        x = pad + c * (max_w + pad)
        h, w = img.shape[:2]
        canvas[y:y + h, x:x + w] = img

    return canvas


def draw_matches_inlier_outlier(img1, img2, kp1, kp2, matches, mask=None):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:] = img2

    if mask is None:
        mask = [1] * len(matches)

    for m, inlier in zip(matches, mask):
        p1 = tuple(map(int, kp1[m.queryIdx].pt))
        p2 = (int(kp2[m.trainIdx].pt[0]) + w1, int(kp2[m.trainIdx].pt[1]))
        color = (0, 200, 0) if inlier else (0, 0, 200)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, -1)
        cv2.circle(canvas, p2, 3, color, -1)

    return canvas
