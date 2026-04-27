"""
批量测试阈值分割算法
"""

import cv2
import numpy as np
import pandas as pd
import json
import os
import sys
from tqdm import tqdm


def load_pupil_bbox(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for shape in data.get('shapes', []):
        if shape['label'] == 'pupil_contour':
            points = shape['points']
            if len(points) >= 2:
                x1, y1 = points[0]
                x2, y2 = points[1]
                return (int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2)))
    return None


def detect_pupil_threshold(image, bbox):
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]

    # 高斯滤波
    roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)

    # 自适应阈值（取最暗20%）
    hist = cv2.calcHist([roi_blur], [0], None, [256], [0, 256])
    hist = hist.flatten()
    cumsum = np.cumsum(hist)
    total = roi.size

    thresh = 0
    for i in range(256):
        if cumsum[i] / total >= 0.2:
            thresh = i
            break

    _, binary = cv2.threshold(roi_blur, thresh, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M['m00'] == 0:
        return None

    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    return (x1 + cx, y1 + cy)


# 路径
PROCESSED_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
RESULTS_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

test_set = pd.read_csv(os.path.join(PROCESSED_DIR, "test_set.csv"))
print(f"测试集规模: {len(test_set)}")

results = []
for idx, row in tqdm(test_set.iterrows(), total=len(test_set)):
    img_path = row['image_path']
    json_path = img_path.replace('images', 'labels').replace('.jpg', '.json')
    true_cx = row['pupil_center_x']
    true_cy = row['pupil_center_y']
    condition = row['condition']

    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        results.append({'image_id': row['image_id'], 'condition': condition, 'success': False, 'error_px': None})
        continue

    bbox = load_pupil_bbox(json_path)
    if bbox is None:
        results.append({'image_id': row['image_id'], 'condition': condition, 'success': False, 'error_px': None})
        continue

    center = detect_pupil_threshold(image, bbox)
    if center is None:
        results.append({'image_id': row['image_id'], 'condition': condition, 'success': False, 'error_px': None})
    else:
        error = ((center[0] - true_cx) ** 2 + (center[1] - true_cy) ** 2) ** 0.5
        results.append({'image_id': row['image_id'], 'condition': condition, 'success': True, 'error_px': error})

df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, "threshold_results.csv"), index=False)

print("\n===== 阈值分割性能 =====")
total = len(df)
success = df['success'].sum()
print(f"成功率: {success / total * 100:.2f}%")

valid_errors = df[df['success']]['error_px']
print(f"平均误差: {valid_errors.mean():.2f} px")
print(f"中位数误差: {valid_errors.median():.2f} px")

print("\n按条件分组:")
for cond in ['normal', 'transition', 'head_pose']:
    cond_df = df[df['condition'] == cond]
    cond_success = cond_df['success'].sum()
    cond_errors = cond_df[cond_df['success']]['error_px']
    print(f"{cond}: 成功率={cond_success / len(cond_df) * 100:.2f}%, 平均误差={cond_errors.mean():.2f}px")