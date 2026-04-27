# src/evaluation/test_radial_symmetry_batch.py
"""
批量测试径向对称变换算法
"""

import cv2
import pandas as pd
import os
import sys
from tqdm import tqdm

sys.path.append("D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/src/preprocessing")
from detect_radial_symmetry import detect_pupil_rst

OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
RESULTS_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

test_set = pd.read_csv(os.path.join(OUTPUT_DIR, "test_set.csv"))
print(f"测试集规模: {len(test_set)}")

results = []
for idx, row in tqdm(test_set.iterrows(), total=len(test_set)):
    img_path = row['image_path']
    json_path = img_path.replace('images', 'labels').replace('.jpg', '.json')
    true_cx, true_cy = row['pupil_center_x'], row['pupil_center_y']
    condition = row['condition']

    img = cv2.imread(img_path)
    if img is None:
        results.append({'image_id': row['image_id'], 'condition': condition,
                        'success': False, 'error_px': None, 'time_ms': None})
        continue

    center, success, elapsed, _ = detect_pupil_rst(img, json_path, visualize=False)
    error = None
    if success and center:
        error = ((center[0] - true_cx) ** 2 + (center[1] - true_cy) ** 2) ** 0.5
    results.append({'image_id': row['image_id'], 'condition': condition,
                    'success': success, 'error_px': error, 'time_ms': elapsed})

df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, "radial_symmetry_results.csv"), index=False)

# 统计
success_rate = df['success'].mean() * 100
valid_errors = df['error_px'].dropna()
print(f"\n===== 径向对称变换性能 =====")
print(f"成功率: {success_rate:.2f}%")
print(f"平均误差: {valid_errors.mean():.2f} px")
print(f"中位数误差: {valid_errors.median():.2f} px")
print(f"平均时间: {df['time_ms'].mean():.2f} ms")

for cond in ['normal', 'transition', 'head_pose']:
    sub = df[df['condition'] == cond]
    sub_err = sub['error_px'].dropna()
    print(f"{cond}: 成功率={sub['success'].mean() * 100:.2f}%, 平均误差={sub_err.mean():.2f}px")