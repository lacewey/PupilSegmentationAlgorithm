import cv2
import os
import numpy as np

# ==================== 配置 ====================
IMAGE_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/results/nine_point_maps"
OUTPUT_PATH = os.path.join(IMAGE_DIR, "trajectory_4in1.png")

# 要拼接的图片（按顺序：S02, S03, S04, S05）
IMAGE_FILES = [
    "S02_nine_point_map_with_trajectory.png",
    "S03_nine_point_map_with_trajectory.png",
    "S04_nine_point_map_with_trajectory.png",
    "S05_nine_point_map_with_trajectory.png"
]
# ==============================================

# 读图
images = []
for f in IMAGE_FILES:
    path = os.path.join(IMAGE_DIR, f)
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {f}")
        exit()
    img = cv2.imread(path)
    if img is None:
        print(f"❌ 无法读取: {f}")
        exit()
    images.append(img)

# 检查尺寸是否一致（标题栏高度可能不同，统一高度）
heights = [img.shape[0] for img in images]
widths = [img.shape[1] for img in images]
print(f"尺寸: {widths} x {heights}")

# 取最小高度，统一缩放（保持比例）
target_h = min(heights)
resized = []
for img in images:
    h, w = img.shape[:2]
    if h != target_h:
        scale = target_h / h
        new_w = int(w * scale)
        resized.append(cv2.resize(img, (new_w, target_h)))
    else:
        resized.append(img)

# 统一宽度（取最小宽度，居中裁剪或缩放）
target_w = min([img.shape[1] for img in resized])
final = []
for img in resized:
    h, w = img.shape[:2]
    if w != target_w:
        # 保持比例缩放
        scale = target_w / w
        new_h = int(h * scale)
        final.append(cv2.resize(img, (target_w, new_h)))
    else:
        final.append(img)

# 再次统一高度（缩放后高度可能不一致）
heights2 = [img.shape[0] for img in final]
target_h2 = min(heights2)
final2 = []
for img in final:
    h, w = img.shape[:2]
    if h != target_h2:
        scale = target_h2 / h
        new_w = int(w * scale)
        final2.append(cv2.resize(img, (new_w, target_h2)))
    else:
        final2.append(img)

# 2×2拼接
row1 = np.hstack([final2[0], final2[1]])
row2 = np.hstack([final2[2], final2[3]])
combined = np.vstack([row1, row2])

cv2.imwrite(OUTPUT_PATH, combined)
print(f"✅ 拼接完成: {OUTPUT_PATH}")
print(f"  尺寸: {combined.shape[1]} x {combined.shape[0]}")