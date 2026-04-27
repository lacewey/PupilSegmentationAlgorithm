"""
批量测试椭圆拟合算法（改进版）
使用改进后的 detect_pupil_ellipse 函数
"""

import cv2
import pandas as pd
import os
import sys
from tqdm import tqdm

# 添加路径
sys.path.append("D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/src/preprocessing")

# 导入改进版椭圆拟合函数
from detect_pupil_ellipse import detect_pupil_ellipse

# =========================================================
# 配置路径
# =========================================================
OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
RESULTS_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# 加载测试集
test_set_path = os.path.join(OUTPUT_DIR, "test_set.csv")
if not os.path.exists(test_set_path):
    print(f"错误: 找不到 {test_set_path}")
    exit(1)

test_set = pd.read_csv(test_set_path)
print(f"测试集规模: {len(test_set)} 张")
print(f"条件分布:\n{test_set['condition'].value_counts()}")

# =========================================================
# 批量测试
# =========================================================
results = []

for idx, row in tqdm(test_set.iterrows(), total=len(test_set), desc="改进版椭圆拟合检测"):
    img_path = row['image_path']
    true_cx = row['pupil_center_x']
    true_cy = row['pupil_center_y']
    condition = row['condition']

    # 读取图像
    image = cv2.imread(img_path)
    if image is None:
        results.append({
            'image_id': row['image_id'],
            'condition': condition,
            'success': False,
            'pred_cx': None,
            'pred_cy': None,
            'error_px': None,
            'time_ms': None,
            'true_cx': true_cx,
            'true_cy': true_cy
        })
        continue

    # 改进版椭圆拟合检测
    json_path = img_path.replace('images', 'labels').replace('.jpg', '.json')
    center, success, elapsed, _ = detect_pupil_ellipse(image, json_path=json_path, visualize=False)

    # 计算像素误差
    error_px = None
    if success and center[0] is not None:
        error_px = ((center[0] - true_cx) ** 2 + (center[1] - true_cy) ** 2) ** 0.5

    results.append({
        'image_id': row['image_id'],
        'condition': condition,
        'success': success,
        'pred_cx': center[0] if success else None,
        'pred_cy': center[1] if success else None,
        'error_px': error_px,
        'time_ms': elapsed,
        'true_cx': true_cx,
        'true_cy': true_cy
    })

# =========================================================
# 保存结果
# =========================================================
results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(RESULTS_DIR, "ellipse_improved_results.csv"), index=False)
print(f"\n✅ 结果已保存: {RESULTS_DIR}/ellipse_improved_results.csv")

# =========================================================
# 统计汇总
# =========================================================
print("\n" + "="*50)
print("改进版椭圆拟合算法性能统计")
print("="*50)

# 总体统计
total = len(results_df)
success_count = results_df['success'].sum()
success_rate = success_count / total * 100

print(f"\n【总体性能】")
print(f"  总样本: {total}")
print(f"  成功检测: {success_count}")
print(f"  失败: {total - success_count}")
print(f"  成功率: {success_rate:.2f}%")

# 处理时间
valid_time = results_df['time_ms'].dropna()
if len(valid_time) > 0:
    print(f"\n【处理时间】")
    print(f"  平均: {valid_time.mean():.2f} ms")
    print(f"  中位数: {valid_time.median():.2f} ms")
    print(f"  标准差: {valid_time.std():.2f} ms")
    print(f"  最小: {valid_time.min():.2f} ms")
    print(f"  最大: {valid_time.max():.2f} ms")
    print(f"  等效FPS: {1000/valid_time.mean():.1f} 帧/秒")

# 像素误差（仅成功检测的）
valid_errors = results_df['error_px'].dropna()
if len(valid_errors) > 0:
    print(f"\n【像素误差】")
    print(f"  平均: {valid_errors.mean():.2f} 像素")
    print(f"  中位数: {valid_errors.median():.2f} 像素")
    print(f"  标准差: {valid_errors.std():.2f} 像素")
    print(f"  75%分位: {valid_errors.quantile(0.75):.2f} 像素")
    print(f"  90%分位: {valid_errors.quantile(0.9):.2f} 像素")

# 按条件分组统计
print(f"\n【按条件分组】")
for condition in ['normal', 'transition', 'head_pose']:
    cond_df = results_df[results_df['condition'] == condition]
    cond_total = len(cond_df)
    cond_success = cond_df['success'].sum()
    cond_rate = cond_success / cond_total * 100 if cond_total > 0 else 0

    cond_errors = cond_df['error_px'].dropna()
    cond_mean_error = cond_errors.mean() if len(cond_errors) > 0 else None
    cond_median_error = cond_errors.median() if len(cond_errors) > 0 else None

    print(f"\n  {condition}:")
    print(f"    样本数: {cond_total}")
    print(f"    成功率: {cond_rate:.2f}%")
    if cond_mean_error:
        print(f"    平均误差: {cond_mean_error:.2f} 像素")
        print(f"    中位数误差: {cond_median_error:.2f} 像素")

# =========================================================
# 与基础版对比
# =========================================================
print("\n" + "="*50)
print("与基础版椭圆拟合对比")
print("="*50)

# 加载基础版结果
basic_results_path = os.path.join(RESULTS_DIR, "ellipse_results.csv")
if os.path.exists(basic_results_path):
    basic_df = pd.read_csv(basic_results_path)
    basic_errors = basic_df['error_px'].dropna()
    basic_time = basic_df['time_ms'].dropna()
    basic_success = basic_df['success'].sum()

    print(f"\n                基础版      改进版      提升")
    print(f"成功率(%):      {basic_success/len(basic_df)*100:.2f}        {success_rate:.2f}        {success_rate - basic_success/len(basic_df)*100:.2f}")
    print(f"平均误差(px):   {basic_errors.mean():.2f}        {valid_errors.mean():.2f}        {basic_errors.mean() - valid_errors.mean():.2f}")
    print(f"中位数误差(px): {basic_errors.median():.2f}        {valid_errors.median():.2f}        {basic_errors.median() - valid_errors.median():.2f}")
    print(f"平均时间(ms):   {basic_time.mean():.2f}        {valid_time.mean():.2f}        {basic_time.mean() - valid_time.mean():.2f}")
else:
    print("未找到基础版结果文件，请先运行基础版测试")

# =========================================================
# 输出失败样本
# =========================================================
failed_df = results_df[results_df['success'] == False]
if len(failed_df) > 0:
    print(f"\n【失败样本示例】共 {len(failed_df)} 张")
    print(failed_df[['image_id', 'condition']].head(10).to_string(index=False))
    if len(failed_df) > 10:
        print(f"  ... 还有 {len(failed_df) - 10} 张")