"""
统一计算四种算法映射后的屏幕坐标误差
基于已有的虚拟校准点（聚类中心）和映射系数
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

# =========================================================
# 路径配置
# =========================================================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"

# 输入文件
CR_CSV = os.path.join(PROJECT_ROOT, "data/processed/test_set_with_cr.csv")

# 四种算法的结果文件
ALGO_RESULTS = {
    "椭圆拟合": os.path.join(PROJECT_ROOT, "results/ellipse_results.csv"),
    "阈值分割": os.path.join(PROJECT_ROOT, "results/threshold_results.csv"),
    "径向对称变换": os.path.join(PROJECT_ROOT, "results/radial_symmetry_results.csv"),
    "YOLOv11": os.path.join(PROJECT_ROOT, "results/yolo_results.csv"),
}

# 屏幕九点坐标（表5.6）
SCREEN_POINTS = np.array([
    [480, 270], [960, 270], [1440, 270],
    [480, 540], [960, 540], [1440, 540],
    [480, 810], [960, 810], [1440, 810]
])

# 九点对应的PCCR聚类中心（表5.7）
# 格式: [vx, vy]
CALIB_PCCR = np.array([
    [94.33, 4.74],  # 点1
    [-14.71, -14.84],  # 点2
    [47.55, -21.48],  # 点3
    [50.64, -1.90],  # 点4
    [5.24, -24.76],  # 点5
    [9.16, 9.76],  # 点6
    [-18.95, 6.60],  # 点7
    [31.24, 15.16],  # 点8
    [26.58, -16.57]  # 点9
])

# =========================================================
# 1. 拟合映射模型（基于真实PCCR → 屏幕坐标）
# =========================================================
print("=" * 60)
print("拟合二阶多项式映射模型（基于表5.7的PCCR和表5.6的屏幕点）")
print("=" * 60)

poly = PolynomialFeatures(degree=2, include_bias=True)
X_calib = poly.fit_transform(CALIB_PCCR)

# 使用Ridge回归（与您的代码一致）
model_x = Ridge(alpha=1e-4).fit(X_calib, SCREEN_POINTS[:, 0])
model_y = Ridge(alpha=1e-4).fit(X_calib, SCREEN_POINTS[:, 1])

# 验证映射精度（自洽性检验）
pred_x = model_x.predict(X_calib)
pred_y = model_y.predict(X_calib)
self_error = np.mean(np.sqrt((pred_x - SCREEN_POINTS[:, 0]) ** 2 + (pred_y - SCREEN_POINTS[:, 1]) ** 2))
print(f"自洽性检验（映射自身误差）: {self_error:.2f} px")
print()

# =========================================================
# 2. 加载CR数据
# =========================================================
df_cr = pd.read_csv(CR_CSV)
print(f"加载CR数据: {len(df_cr)} 个样本")

# =========================================================
# 3. 对每种算法计算映射误差
# =========================================================
results_summary = []

for algo_name, algo_path in ALGO_RESULTS.items():
    print(f"\n{'=' * 60}")
    print(f"处理算法: {algo_name}")
    print(f"文件: {algo_path}")

    if not os.path.exists(algo_path):
        print(f"❌ 文件不存在，跳过")
        continue

    # 读取算法检测结果
    df_algo = pd.read_csv(algo_path)
    print(f"  检测结果样本数: {len(df_algo)}")

    # 检查必要列
    if 'pred_cx' not in df_algo.columns or 'pred_cy' not in df_algo.columns:
        print(f"  ❌ 缺少 pred_cx/pred_cy 列，跳过")
        continue

    if 'image_id' not in df_algo.columns:
        print(f"  ❌ 缺少 image_id 列，跳过")
        continue

    # 合并CR数据和检测结果
    df = df_cr[['image_id', 'cr_point1_x', 'cr_point1_y']].copy()
    df = df.merge(df_algo[['image_id', 'pred_cx', 'pred_cy']], on='image_id', how='inner')

    # 计算PCCR向量
    df['vx'] = df['pred_cx'] - df['cr_point1_x']
    df['vy'] = df['pred_cy'] - df['cr_point1_y']

    # 清洗无效数据
    df = df.dropna(subset=['vx', 'vy'])
    df = df[(df['vx'] != 0) & (df['vy'] != 0)]
    print(f"  有效PCCR样本: {len(df)}")

    if len(df) < 50:
        print(f"  ⚠️ 有效样本不足50，跳过")
        continue

    # 使用DBSCAN筛选核心簇（与您的代码一致）
    from sklearn.cluster import DBSCAN

    pccr_vals = df[['vx', 'vy']].values
    db = DBSCAN(eps=15, min_samples=5).fit(pccr_vals)
    core_mask = (db.labels_ != -1)
    df_core = df[core_mask].copy()
    print(f"  核心簇样本: {len(df_core)}")

    if len(df_core) < 9:
        print(f"  ⚠️ 核心簇样本不足9，跳过")
        continue

    # 对所有核心样本预测屏幕坐标
    X_all = poly.transform(df_core[['vx', 'vy']])
    df_core['pred_screen_x'] = model_x.predict(X_all)
    df_core['pred_screen_y'] = model_y.predict(X_all)

    # 计算映射后的预测范围
    print(f"\n  预测屏幕坐标范围:")
    print(f"    X: [{df_core['pred_screen_x'].min():.2f}, {df_core['pred_screen_x'].max():.2f}]")
    print(f"    Y: [{df_core['pred_screen_y'].min():.2f}, {df_core['pred_screen_y'].max():.2f}]")

    # 计算各屏幕点附近的映射误差
    errors = []
    for i, (pccr_ref, screen_true) in enumerate(zip(CALIB_PCCR, SCREEN_POINTS)):
        # 找距离当前PCCR最近的核心样本
        distances = np.sqrt((df_core['vx'] - pccr_ref[0]) ** 2 + (df_core['vy'] - pccr_ref[1]) ** 2)
        nearest_idx = distances.argsort()[:min(50, len(df_core))]

        pred_x_mean = df_core.iloc[nearest_idx]['pred_screen_x'].mean()
        pred_y_mean = df_core.iloc[nearest_idx]['pred_screen_y'].mean()

        error_x = pred_x_mean - screen_true[0]
        error_y = pred_y_mean - screen_true[1]
        error_euc = np.sqrt(error_x ** 2 + error_y ** 2)

        errors.append({
            'point_id': i + 1,
            'true_x': screen_true[0],
            'true_y': screen_true[1],
            'pred_x': pred_x_mean,
            'pred_y': pred_y_mean,
            'error_x': error_x,
            'error_y': error_y,
            'error_euc': error_euc
        })

    # 计算平均误差
    avg_error_x = np.mean([abs(e['error_x']) for e in errors])
    avg_error_y = np.mean([abs(e['error_y']) for e in errors])
    avg_error_euc = np.mean([e['error_euc'] for e in errors])
    max_error_euc = np.max([e['error_euc'] for e in errors])

    print(f"\n  映射误差统计（基于9个校准点）:")
    print(f"    平均欧氏误差: {avg_error_euc:.2f} px")
    print(f"    横轴平均误差: {avg_error_x:.2f} px")
    print(f"    纵轴平均误差: {avg_error_y:.2f} px")
    print(f"    最大欧氏误差: {max_error_euc:.2f} px")

    # 保存结果
    results_summary.append({
        '算法': algo_name,
        '平均欧氏误差(px)': round(avg_error_euc, 2),
        '横轴误差(px)': round(avg_error_x, 2),
        '纵轴误差(px)': round(avg_error_y, 2),
        '最大误差(px)': round(max_error_euc, 2),
        '预测X范围': f"[{df_core['pred_screen_x'].min():.0f}, {df_core['pred_screen_x'].max():.0f}]",
        '预测Y范围': f"[{df_core['pred_screen_y'].min():.0f}, {df_core['pred_screen_y'].max():.0f}]"
    })

    # 保存详细误差到CSV
    error_df = pd.DataFrame(errors)
    error_df.to_csv(os.path.join(PROJECT_ROOT, f"results/{algo_name}_mapping_errors.csv"), index=False)
    print(f"  ✅ 详细误差已保存: results/{algo_name}_mapping_errors.csv")

# =========================================================
# 4. 输出对比表格
# =========================================================
print("\n" + "=" * 80)
print("表 四种算法映射后屏幕坐标误差对比")
print("=" * 80)

if results_summary:
    summary_df = pd.DataFrame(results_summary)
    print(summary_df.to_string(index=False))

    # 保存到CSV
    summary_df.to_csv(os.path.join(PROJECT_ROOT, "results/mapping_errors_comparison.csv"), index=False)
    print(f"\n✅ 对比结果已保存: results/mapping_errors_comparison.csv")
else:
    print("没有成功处理任何算法")

print("\n" + "=" * 80)