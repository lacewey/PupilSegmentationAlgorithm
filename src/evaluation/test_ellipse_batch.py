import cv2
import pandas as pd
import os
import sys
import numpy as np
from tqdm import tqdm

# 添加路径
sys.path.append("D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/src/preprocessing")

# 导入椭圆拟合函数
from detect_pupil_ellipse import detect_pupil_ellipse

# =========================================================
# 配置
# =========================================================
OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
RESULTS_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/results"
EXAMPLE_DIR = os.path.join(RESULTS_DIR, "examples")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(EXAMPLE_DIR, exist_ok=True)

TOLERANCE = 10  # 容忍半径10px
TOP_N_EXAMPLES = 3  # 每类保存3个高误差示例图

# 加载测试集
test_set = pd.read_csv(os.path.join(OUTPUT_DIR, "test_set.csv"))
print(f"测试集规模: {len(test_set)}")

# =========================================================
# 批量测试
# =========================================================
results = []

for idx, row in tqdm(test_set.iterrows(), total=len(test_set)):
    img_path = row['image_path']
    true_cx = row['pupil_center_x']
    true_cy = row['pupil_center_y']
    condition = row['condition']

    image = cv2.imread(img_path)
    if image is None:
        results.append({'condition': condition, 'success': False, 'error_px': None, 'image_path': img_path})
        continue

    # 调用椭圆拟合函数
    center, success, elapsed, vis_img = detect_pupil_ellipse(image, visualize=True)

    if not success or center[0] is None:
        results.append({'condition': condition, 'success': False, 'error_px': None, 'image_path': img_path})
    else:
        error = np.hypot(center[0] - true_cx, center[1] - true_cy)
        results.append({'condition': condition, 'success': True, 'error_px': error, 'image_path': img_path, 'vis_img': vis_img})

df = pd.DataFrame(results)

# =========================================================
# 评估指标
# =========================================================
print("\n" + "="*60)
print(f"椭圆拟合算法评估（容忍半径={TOLERANCE}px）")
print("="*60)

for cond in ['normal', 'transition', 'head_pose']:
    sub = df[df['condition'] == cond]
    total = len(sub)
    success_mask = sub['success'] == True
    success_count = success_mask.sum()
    errors = sub[success_mask]['error_px'].dropna()

    mean_err = errors.mean() if len(errors) > 0 else 0.0
    median_err = errors.median() if len(errors) > 0 else 0.0
    dr_k = ((sub['success'] == True) & (sub['error_px'] <= TOLERANCE)).sum() / total * 100
    detection_rate = success_count / total * 100

    print(f"\n【{cond}】")
    print(f"  样本数: {total}")
    print(f"  检测成功率: {detection_rate:.2f}%")
    print(f"  平均误差: {mean_err:.2f} px")
    print(f"  中位数误差: {median_err:.2f} px")
    print(f"  DR_{TOLERANCE} (误差≤{TOLERANCE}px占比): {dr_k:.2f}%")
    if len(errors) > 0:
        print(f"  最大误差: {errors.max():.2f} px")

    # =====================================================
    # 保存高误差示例图
    # =====================================================
    top_errors = sub[success_mask].nlargest(TOP_N_EXAMPLES, 'error_px')
    for i, row_err in top_errors.iterrows():
        vis = row_err['vis_img']
        filename = f"{cond}_high_error_{i}.png"
        cv2.imwrite(os.path.join(EXAMPLE_DIR, filename), vis)

# =========================================================
# 整体统计
# =========================================================
total_all = len(df)
success_all = df['success'].sum()
errors_all = df[df['success'] == True]['error_px'].dropna()
mean_err_all = errors_all.mean() if len(errors_all) > 0 else 0.0
median_err_all = errors_all.median() if len(errors_all) > 0 else 0.0
dr_k_all = ((df['success'] == True) & (df['error_px'] <= TOLERANCE)).sum() / total_all * 100
detection_rate_all = success_all / total_all * 100

print(f"\n【整体】")
print(f"  样本数: {total_all}")
print(f"  检测成功率: {detection_rate_all:.2f}%")
print(f"  平均误差: {mean_err_all:.2f} px")
print(f"  中位数误差: {median_err_all:.2f} px")
print(f"  DR_{TOLERANCE} (误差≤{TOLERANCE}px占比): {dr_k_all:.2f}%")
if len(errors_all) > 0:
    print(f"  最大误差: {errors_all.max():.2f} px")

print("\n示例图已保存至:", EXAMPLE_DIR)