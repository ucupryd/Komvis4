import os
import shutil
import urllib.request

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(APP_DIR, "data")
DB_DIR = os.path.join(DATA_DIR, "database")
TPL_DIR = os.path.join(DATA_DIR, "templates")
QUERY_DIR = os.path.join(DATA_DIR, "query")

for d in [DB_DIR, TPL_DIR, QUERY_DIR]:
    os.makedirs(d, exist_ok=True)


def dl(url, path, label=""):
    if os.path.exists(path):
        im = cv2.imread(path)
        if im is not None:
            print(f"  [SKIP] {os.path.basename(path)} ({im.shape[1]}x{im.shape[0]})")
            return True
    print(f"  [DL] {label or os.path.basename(path)}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is not None:
            cv2.imwrite(path, im)
            print(f"  [OK] {os.path.basename(path)} ({im.shape[1]}x{im.shape[0]})")
            return True
        with open(path, "wb") as f:
            f.write(data)
        print(f"  [OK] {os.path.basename(path)} (raw)")
        return True
    except Exception as e:
        print(f"  [FAIL] {os.path.basename(path)}: {e}")
        return False


def first_ok(candidates):
    for url, path, label in candidates:
        if dl(url, path, label):
            return True
    return False


print("=" * 60)
print("Download images for FeatureMatch Vision App")
print("=" * 60)

# Main assets
first_ok([
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/70/Checkerboard_pattern.svg/480px-Checkerboard_pattern.svg.png",
        os.path.join(DB_DIR, "checkerboard.jpg"),
        "checkerboard",
    ),
    (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/building.jpg",
        os.path.join(DB_DIR, "checkerboard.jpg"),
        "checkerboard fallback",
    ),
])

dl(
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/building.jpg",
    os.path.join(DB_DIR, "bangunan.jpg"),
    "building",
)

dl(
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg",
    os.path.join(DB_DIR, "scene_full.jpg"),
    "scene full",
)

img_full = cv2.imread(os.path.join(DB_DIR, "scene_full.jpg"))
if img_full is not None:
    h_f, w_f = img_full.shape[:2]
    overlap = w_f // 4
    img_left = img_full[:, : w_f // 2 + overlap]
    img_right = img_full[:, w_f // 2 - overlap :]
    cv2.imwrite(os.path.join(DB_DIR, "scene_left.jpg"), img_left)
    cv2.imwrite(os.path.join(DB_DIR, "scene_right.jpg"), img_right)

first_ok([
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a7/Camponotus_flavomarginatus_ant.jpg/400px-Camponotus_flavomarginatus_ant.jpg",
        os.path.join(DB_DIR, "objek_buku.jpg"),
        "objek buku",
    ),
    (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/building.jpg",
        os.path.join(DB_DIR, "objek_buku.jpg"),
        "objek buku fallback",
    ),
])

first_ok([
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Sunflower_from_Silesia2.jpg/320px-Sunflower_from_Silesia2.jpg",
        os.path.join(DB_DIR, "objek_poster.jpg"),
        "objek poster",
    ),
])

dl(
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/fruits.jpg",
    os.path.join(DB_DIR, "objek_kartu.jpg"),
    "objek kartu",
)

for src_name, dst_name in [
    ("objek_buku.jpg", "scene_buku.jpg"),
    ("objek_poster.jpg", "scene_poster.jpg"),
    ("objek_kartu.jpg", "scene_kartu.jpg"),
]:
    src_path = os.path.join(DB_DIR, src_name)
    dst_path = os.path.join(DB_DIR, dst_name)
    if os.path.exists(dst_path):
        continue
    src_img = cv2.imread(src_path)
    if src_img is None:
        continue
    scene = np.ones((500, 700, 3), dtype=np.uint8) * 180
    bg = cv2.imread(os.path.join(DB_DIR, "bangunan.jpg"))
    if bg is not None:
        scene = cv2.resize(bg, (700, 500))
    h_s, w_s = src_img.shape[:2]
    src_pts = np.float32([[0, 0], [w_s, 0], [w_s, h_s], [0, h_s]])
    dst_pts = np.float32([[150, 80], [480, 60], [500, 380], [130, 400]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(src_img, M, (700, 500))
    mask = cv2.warpPerspective(np.ones_like(src_img) * 255, M, (700, 500)) > 128
    scene[mask] = warped[mask]
    cv2.imwrite(dst_path, scene)


dl(
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg",
    os.path.join(DB_DIR, "tekstur_kompleks.jpg"),
    "tekstur",
)

first_ok([
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d0/QR_code_for_mobile_English_Wikipedia.svg/480px-QR_code_for_mobile_English_Wikipedia.svg.png",
        os.path.join(DB_DIR, "ar_marker.jpg"),
        "ar marker",
    ),
    (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/building.jpg",
        os.path.join(DB_DIR, "ar_marker.jpg"),
        "ar marker fallback",
    ),
])

img_template = cv2.imread(os.path.join(DB_DIR, "objek_buku.jpg"))
if img_template is not None:
    img_template = cv2.resize(img_template, (300, 400))
    h_t, w_t = img_template.shape[:2]
    for angle in [0, 15, 30, 45, 90]:
        out_path = os.path.join(DB_DIR, f"buku_rot{angle}.jpg")
        if not os.path.exists(out_path):
            M = cv2.getRotationMatrix2D((w_t // 2, h_t // 2), angle, 1.0)
            rot = cv2.warpAffine(img_template, M, (w_t, h_t), borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(out_path, rot)
    for scale_pct in [50, 75, 100, 150, 200]:
        out_path = os.path.join(DB_DIR, f"buku_scale{scale_pct}.jpg")
        if not os.path.exists(out_path):
            sc = scale_pct / 100.0
            nw, nh = int(w_t * sc), int(h_t * sc)
            scaled = cv2.resize(img_template, (nw, nh))
            cv2.imwrite(out_path, scaled)
    for brightness in [-80, -40, 0, 40, 80]:
        out_path = os.path.join(DB_DIR, f"buku_bright{brightness:+d}.jpg")
        if not os.path.exists(out_path):
            bright = cv2.convertScaleAbs(img_template, alpha=1.0, beta=brightness)
            cv2.imwrite(out_path, bright)

pano_base = cv2.imread(os.path.join(DB_DIR, "bangunan.jpg"))
if pano_base is not None:
    pano_wide = np.hstack([pano_base, pano_base])
    w_wide = pano_wide.shape[1]
    overlap_p = w_wide // 5
    w_each = w_wide // 2
    names = ["pano_left", "pano_center", "pano_right"]
    starts = [0, w_each // 2 - overlap_p // 2, w_each - overlap_p]
    for name, start in zip(names, starts):
        end = min(start + w_each, w_wide)
        pano_crop = pano_wide[:, start:end]
        cv2.imwrite(os.path.join(DB_DIR, f"{name}.jpg"), pano_crop)

# Copy a small set into templates and query folders
for name in ["objek_buku.jpg", "objek_poster.jpg", "objek_kartu.jpg"]:
    src = os.path.join(DB_DIR, name)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(TPL_DIR, name))

for name in ["scene_buku.jpg", "scene_poster.jpg", "scene_kartu.jpg"]:
    src = os.path.join(DB_DIR, name)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(QUERY_DIR, name))

print("\n[OK] Download finished")
