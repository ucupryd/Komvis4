import os
from typing import List, Tuple

import cv2


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def list_images(folder: str, exts: Tuple[str, ...] = IMAGE_EXTS) -> List[str]:
    if not os.path.isdir(folder):
        return []
    files = []
    for name in os.listdir(folder):
        if name.lower().endswith(exts):
            files.append(os.path.join(folder, name))
    return sorted(files)


def load_image(path: str, color: bool = True):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(path, flag)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def safe_imwrite(path: str, image) -> None:
    folder = os.path.dirname(path)
    if folder:
        ensure_dir(folder)
    ok = cv2.imwrite(path, image)
    if not ok:
        raise ValueError(f"Failed to write image: {path}")
