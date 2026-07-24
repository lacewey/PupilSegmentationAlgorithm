import os
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from ultralytics import YOLO

# =========================================================
# 设置中文字体
# =========================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# =========================================================
# 路径配置
# =========================================================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
TEST_CSV = f'{PROJECT_ROOT}/data/processed/test_set.csv'
MODEL_PATH = f'{PROJECT_ROOT}/models/yolo11n_pupil/weights/best.pt'
RESULTS_DIR = f'{PROJECT_ROOT}/results'
os.makedirs(RESULTS_DIR, exist_ok=True)

TOLERANCE = 10  # 容忍半径10px


def load_test_set():
    """加载测试集"""
    test_set = pd.read_csv(TEST_CSV)
    return test_set


def detect_yolo(image, model):
    """YOLO检测瞳孔，返回中心点"""
    det = model(image, verbose=False)[0]
    if det.boxes is None or len(det.boxes) == 0:
        return None
    # 取置信度最高的框
    x1, y1, x2, y2 = det.boxes[0].xyxy[0].tolist()
    pred_cx = (x1 + x2) / 2
    pred_cy = (y1 + y2) / 2
    return (int(pred_cx), int(pred_cy))


def calc_dr(errors, threshold):
    """计算误差≤threshold的样本占比 (%)"""
    errors = errors.dropna()
    if len(errors) == 0:
        return 0.0
    return (errors <= threshold).mean() * 100


# =========================================================
# 1. 批量检测
# =========================================================
print("=" * 60)
print("YOLOv11 批量检测")
print("=" * 60)

test_set = load_test_set()
print(f"测试集规模: {len(test_set)}")

# 加载模型
model = YOLO(MODEL_PATH)

results = []

for _, row in tqdm(test_set.iterrows(), total=len(test_set), desc="YOLOv11检测"):
    img_path = row['image_path']
    true_cx, true_cy = row['pupil_center_x'], row['pupil_center_y']
    condition = row['condition']

    img = cv2.imread(img_path)
    if img is None:
        results.append({'condition': condition, 'success': False, 'error_px': None})
        continue

    center = detect_yolo(img, model)

    if center is None:
        results.append({'condition': condition, 'success': False, 'error_px': None})
    else:
        error = np.hypot(center[0] - true_cx, center[1] - true_cy)
        results.append({'condition': condition, 'success': True, 'error_px': error})

df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, "yolo_results.csv"), index=False)
print(f"\n✅ 结果已保存: {RESULTS_DIR}/yolo_results.csv")

# =========================================================
# 2. 定位指标统计
# =========================================================
print("\n" + "=" * 70)
print("YOLOv11算法评估（眼动追踪领域标准指标）")
print("=" * 70)

summary = []
label_map = {'normal': '正常', 'transition': '过渡', 'head_pose': '头部姿态'}

for cond in ['normal', 'transition', 'head_pose']:
    sub = df[df['condition'] == cond]
    total = len(sub)

    success_count = sub['success'].sum()
    success_rate = success_count / total * 100

    errors = sub[sub['success'] == True]['error_px'].dropna()

    if len(errors) > 0:
        mean_err = errors.mean()
        median_err = errors.median()
        max_err = errors.max()
        std_err = errors.std()

        dr5 = calc_dr(errors, 5)
        dr10 = calc_dr(errors, 10)
        dr15 = calc_dr(errors, 15)
        dr20 = calc_dr(errors, 20)
    else:
        mean_err = median_err = max_err = std_err = 0.0
        dr5 = dr10 = dr15 = dr20 = 0.0

    print(f"\n【{label_map.get(cond, cond)}】")
    print(f"  样本数: {total}")
    print(f"  检测成功率: {success_rate:.2f}%")
    print(f"  平均误差: {mean_err:.2f} px")
    print(f"  中位数误差: {median_err:.2f} px")
    print(f"  误差标准差: {std_err:.2f} px")
    print(f"  最大误差: {max_err:.2f} px")
    print(f"  DR5 (≤5px): {dr5:.2f}%")
    print(f"  DR10 (≤10px): {dr10:.2f}%")
    print(f"  DR15 (≤15px): {dr15:.2f}%")
    print(f"  DR20 (≤20px): {dr20:.2f}%")

    summary.append({
        'condition': cond,
        'samples': total,
        'success_rate': success_rate,
        'mean_error': mean_err,
        'median_error': median_err,
        'std_error': std_err,
        'max_error': max_err,
        'dr5': dr5,
        'dr10': dr10,
        'dr15': dr15,
        'dr20': dr20
    })

# 整体统计
errors_all = df[df['success'] == True]['error_px'].dropna()
success_rate_all = df['success'].sum() / len(df) * 100

print(f"\n【整体】")
print(f"  样本数: {len(df)}")
print(f"  检测成功率: {success_rate_all:.2f}%")
print(f"  平均误差: {errors_all.mean():.2f} px")
print(f"  中位数误差: {errors_all.median():.2f} px")
print(f"  误差标准差: {errors_all.std():.2f} px")
print(f"  最大误差: {errors_all.max():.2f} px")
print(f"  DR5: {calc_dr(errors_all, 5):.2f}%")
print(f"  DR10: {calc_dr(errors_all, 10):.2f}%")
print(f"  DR15: {calc_dr(errors_all, 15):.2f}%")
print(f"  DR20: {calc_dr(errors_all, 20):.2f}%")

summary.append({
    'condition': 'overall',
    'samples': len(df),
    'success_rate': success_rate_all,
    'mean_error': errors_all.mean(),
    'median_error': errors_all.median(),
    'std_error': errors_all.std(),
    'max_error': errors_all.max(),
    'dr5': calc_dr(errors_all, 5),
    'dr10': calc_dr(errors_all, 10),
    'dr15': calc_dr(errors_all, 15),
    'dr20': calc_dr(errors_all, 20)
})

# =========================================================
# 3. 保存CSV
# =========================================================
summary_df = pd.DataFrame(summary)
summary_df.to_csv(os.path.join(RESULTS_DIR, "yolo_metrics.csv"), index=False, encoding='utf-8-sig')
print(f"\n✅ 指标已保存: {RESULTS_DIR}/yolo_metrics.csv")

# =========================================================
# 4. 生成误差累积分布图（CDF）
# =========================================================
plt.figure(figsize=(8, 6))

colors = {'normal': 'blue', 'transition': 'orange', 'head_pose': 'red', 'overall': 'green'}

for cond in ['normal', 'transition', 'head_pose', 'overall']:
    if cond == 'overall':
        errors_plot = errors_all
        label = '整体'
    else:
        sub = df[df['condition'] == cond]
        errors_plot = sub[sub['success'] == True]['error_px'].dropna()
        label = label_map.get(cond, cond)

    if len(errors_plot) > 0:
        sorted_errors = np.sort(errors_plot)
        cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
        plt.plot(sorted_errors, cdf, label=label, color=colors.get(cond, 'black'), linewidth=2)

plt.xlabel('像素误差 (px)', fontsize=12)
plt.ylabel('累积成功率 (%)', fontsize=12)
plt.title('YOLOv11算法 - 误差累积分布曲线 (CDF)', fontsize=14)
plt.xlim(0, 50)
plt.ylim(0, 100)
plt.grid(True, alpha=0.3)
plt.legend(loc='lower right')
plt.tight_layout()

cdf_path = os.path.join(RESULTS_DIR, "yolo_cdf_curve.png")
plt.savefig(cdf_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ CDF曲线已保存: {cdf_path}")

# =========================================================
# 5. 打印论文表格格式
# =========================================================
print("\n" + "=" * 70)
print("论文表4.4 YOLOv11算法评估结果（容忍半径=10px）")
print("=" * 70)
print(f"\n{'条件':<12} {'样本数':<8} {'成功率':<10} {'平均误差':<12} {'中位数误差':<12} {'DR10':<10}")
print("-" * 70)

for row in summary:
    if row['condition'] == 'overall':
        print(
            f"{'整体':<12} {row['samples']:<8} {row['success_rate']:<9.2f}% {row['mean_error']:<11.2f} {row['median_error']:<11.2f} {row['dr10']:<9.2f}%")
    else:
        cond_name = label_map.get(row['condition'], row['condition'])
        print(
            f"{cond_name:<12} {row['samples']:<8} {row['success_rate']:<9.2f}% {row['mean_error']:<11.2f} {row['median_error']:<11.2f} {row['dr10']:<9.2f}%")
print("=" * 70)

print("\n🎉 评估完成！")