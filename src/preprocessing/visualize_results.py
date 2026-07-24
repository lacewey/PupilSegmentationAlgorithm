# compute_precision_recall_f1.py
import pandas as pd
import numpy as np
import os

PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

TOLERANCE = 10

# 加载测试集（包含 condition 和真值）
test_set = pd.read_csv(os.path.join(PROJECT_ROOT, "data/processed/test_set.csv"))
test_set = test_set[['image_id', 'condition', 'pupil_center_x', 'pupil_center_y']]


def compute_metrics(df, name):
    print(f"\n{'=' * 50}")
    print(f"{name}")
    print(f"{'=' * 50}")

    # 检查是否有 'success' 列（传统算法可能有）
    if 'success' in df.columns:
        df = df[df['success'] == True]

    # 计算误差
    df['error'] = np.sqrt((df['pred_cx'] - df['pupil_center_x']) ** 2 +
                          (df['pred_cy'] - df['pupil_center_y']) ** 2)
    df['correct'] = df['error'] <= TOLERANCE

    results = []
    for condition in ['normal', 'transition', 'head_pose']:
        sub = df[df['condition'] == condition]
        total = len(sub)
        if total == 0:
            continue
        correct = sub['correct'].sum()
        precision = correct / total
        recall = correct / total
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        mean_err = sub['error'].mean()
        median_err = sub['error'].median()

        results.append({
            'condition': condition,
            'total': total,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mean_error': mean_err,
            'median_error': median_err
        })
        print(f"{condition}: 样本={total}, 正确={correct}, "
              f"精确率={precision * 100:.2f}%, 召回率={recall * 100:.2f}%, F1={f1 * 100:.2f}%, "
              f"平均误差={mean_err:.2f}px")

    return results


# =========================================================
# 1. 椭圆拟合
# =========================================================
ellipse_df = pd.read_csv(os.path.join(RESULTS_DIR, "ellipse_results.csv"))
ellipse_df = ellipse_df[ellipse_df['pred_cx'].notna()]
df = test_set.merge(ellipse_df, on='image_id', how='inner')
compute_metrics(df, "椭圆拟合算法")

# =========================================================
# 2. 阈值分割
# =========================================================
threshold_df = pd.read_csv(os.path.join(RESULTS_DIR, "threshold_results.csv"))
threshold_df = threshold_df[threshold_df['pred_cx'].notna()]
df = test_set.merge(threshold_df, on='image_id', how='inner')
compute_metrics(df, "阈值分割算法")

# =========================================================
# 3. 径向对称变换
# =========================================================
radial_df = pd.read_csv(os.path.join(RESULTS_DIR, "radial_symmetry_results.csv"))
radial_df = radial_df[radial_df['pred_cx'].notna()]
df = test_set.merge(radial_df, on='image_id', how='inner')
compute_metrics(df, "径向对称变换算法")

# =========================================================
# 4. YOLOv11
# =========================================================
yolo_df = pd.read_csv(os.path.join(RESULTS_DIR, "yolo_predictions.csv"))
yolo_df = yolo_df[yolo_df['pred_cx'].notna()]
df = test_set.merge(yolo_df, on='image_id', how='inner')
compute_metrics(df, "YOLOv11算法")