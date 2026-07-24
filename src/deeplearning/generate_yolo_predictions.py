"""
用训练好的 YOLO 模型在测试集上推理，生成预测瞳孔中心 CSV
输出：results/yolo_predictions.csv（包含 image_id, pred_cx, pred_cy）
"""

import cv2
import pandas as pd
import os
from tqdm import tqdm
from ultralytics import YOLO

# =========================================================
# 配置路径
# =========================================================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
MODEL_PATH = os.path.join(PROJECT_ROOT, "models/yolo11n_pupil/weights/best.pt")
TEST_CSV_PATH = os.path.join(PROJECT_ROOT, "data/processed/test_set.csv")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "results/yolo_predictions.csv")

# =========================================================
# 加载模型和测试集
# =========================================================
print("加载 YOLO 模型...")
model = YOLO(MODEL_PATH)

test_set = pd.read_csv(TEST_CSV_PATH)
print(f"测试集规模: {len(test_set)} 张")

# =========================================================
# 批量推理
# =========================================================
results = []

for idx, row in tqdm(test_set.iterrows(), total=len(test_set), desc="YOLO 推理"):
    img_path = row['image_path']
    image = cv2.imread(img_path)
    if image is None:
        continue

    # YOLO 推理
    det = model(image, verbose=False)[0]
    if det.boxes is None or len(det.boxes) == 0:
        # 未检测到瞳孔，记录为空
        results.append({
            'image_id': row['image_id'],
            'pred_cx': None,
            'pred_cy': None
        })
        continue

    # 取第一个检测框（置信度最高）
    box = det.boxes[0]
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    pred_cx = (x1 + x2) / 2.0
    pred_cy = (y1 + y2) / 2.0

    results.append({
        'image_id': row['image_id'],
        'pred_cx': pred_cx,
        'pred_cy': pred_cy
    })

# =========================================================
# 保存结果
# =========================================================
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ 已保存: {OUTPUT_CSV}")
print(f"成功推理: {df['pred_cx'].notna().sum()} / {len(df)} 张")