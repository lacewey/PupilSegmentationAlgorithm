"""
完整代码：计算四种算法的映射系数和误差
输出：表5.8 映射系数 + 表5.9 映射误差对比
"""

import pandas as pd
import numpy as np
import os
from sklearn.cluster import DBSCAN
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

# =========================================================
# 校准数据（表5.7的对应关系）
# =========================================================
# 顺序：按照屏幕位置排序（左上→右上→左中→中心→右中→左下→中下→右下）
CALIB_PCCR = np.array([
    [5.24, -24.76],  # 点1: (480, 270) 左上
    [26.58, -16.57],  # 点2: (960, 270) 中上
    [47.55, -21.48],  # 点3: (1440, 270) 右上
    [-14.71, -14.84],  # 点4: (480, 540) 左中
    [9.16, 9.76],  # 点5: (960, 540) 中心
    [50.64, -1.90],  # 点6: (1440, 540) 右中
    [-18.95, 6.60],  # 点7: (480, 810) 左下
    [31.24, 15.16],  # 点8: (960, 810) 中下
    [94.33, 4.74],  # 点9: (1440, 810) 右下
])

SCREEN_POINTS = np.array([
    [480, 270], [960, 270], [1440, 270],
    [480, 540], [960, 540], [1440, 540],
    [480, 810], [960, 810], [1440, 810],
])

# =========================================================
# 1. 拟合映射模型（基于真实数据）
# =========================================================
print("=" * 80)
print("表5.8 二阶多项式映射系数")
print("=" * 80)

poly = PolynomialFeatures(degree=2, include_bias=True)
X_calib = poly.fit_transform(CALIB_PCCR)

# 训练X和Y方向的模型
model_x = Ridge(alpha=1e-4).fit(X_calib, SCREEN_POINTS[:, 0])
model_y = Ridge(alpha=1e-4).fit(X_calib, SCREEN_POINTS[:, 1])

# 输出映射系数
print("\nX方向映射系数（屏幕X坐标 = a0 + a1*vx + a2*vy + a3*vx*vy + a4*vx² + a5*vy²）:")
print(f"  a0 (常数项) = {model_x.intercept_:.6f}")
coef_x = model_x.coef_.flatten()
print(f"  a1 (vx)     = {coef_x[0]:.6f}")
print(f"  a2 (vy)     = {coef_x[1]:.6f}")
print(f"  a3 (vx*vy)  = {coef_x[2]:.6f}")
print(f"  a4 (vx²)    = {coef_x[3]:.6f}")
print(f"  a5 (vy²)    = {coef_x[4]:.6f}")

print("\nY方向映射系数（屏幕Y坐标 = b0 + b1*vx + b2*vy + b3*vx*vy + b4*vx² + b5*vy²）:")
print(f"  b0 (常数项) = {model_y.intercept_:.6f}")
coef_y = model_y.coef_.flatten()
print(f"  b1 (vx)     = {coef_y[0]:.6f}")
print(f"  b2 (vy)     = {coef_y[1]:.6f}")
print(f"  b3 (vx*vy)  = {coef_y[2]:.6f}")
print(f"  b4 (vx²)    = {coef_y[3]:.6f}")
print(f"  b5 (vy²)    = {coef_y[4]:.6f}")

# 验证自洽性
pred_x = model_x.predict(X_calib)
pred_y = model_y.predict(X_calib)
self_errors = np.sqrt((pred_x - SCREEN_POINTS[:, 0]) ** 2 + (pred_y - SCREEN_POINTS[:, 1]) ** 2)
print(f"\n映射模型自洽性检验（平均误差）: {np.mean(self_errors):.2f} px")

# =========================================================
# 2. 加载CR数据
# =========================================================
print("\n" + "=" * 80)
print("加载数据")
print("=" * 80)

df_cr = pd.read_csv(CR_CSV)
print(f"CR数据: {len(df_cr)} 个样本")

# =========================================================
# 3. 对每种算法计算映射误差
# =========================================================
print("\n" + "=" * 80)
print("表5.9 四种算法映射后屏幕坐标误差对比")
print("=" * 80)

results_summary = []

for algo_name, algo_path in ALGO_RESULTS.items():
    print(f"\n{'─' * 50}")
    print(f"算法: {algo_name}")

    if not os.path.exists(algo_path):
        print(f"  ❌ 文件不存在: {algo_path}")
        continue

    df_algo = pd.read_csv(algo_path)

    # 检查必要列
    if 'pred_cx' not in df_algo.columns or 'pred_cy' not in df_algo.columns:
        print(f"  ❌ 缺少 pred_cx/pred_cy 列")
        continue

    # 合并数据
    df = df_cr[['image_id', 'cr_point1_x', 'cr_point1_y']].copy()
    df = df.merge(df_algo[['image_id', 'pred_cx', 'pred_cy']], on='image_id', how='inner')

    # 计算PCCR
    df['vx'] = df['pred_cx'] - df['cr_point1_x']
    df['vy'] = df['pred_cy'] - df['cr_point1_y']
    df = df.dropna(subset=['vx', 'vy'])
    df = df[(df['vx'] != 0) & (df['vy'] != 0)]
    print(f"  有效PCCR样本: {len(df)}")

    if len(df) < 50:
        print(f"  ⚠️ 样本不足，跳过")
        continue

    # DBSCAN筛选核心簇
    pccr_vals = df[['vx', 'vy']].values
    db = DBSCAN(eps=15, min_samples=5).fit(pccr_vals)
    df_core = df[db.labels_ != -1].copy()
    print(f"  核心簇样本: {len(df_core)}")

    if len(df_core) < 9:
        print(f"  ⚠️ 核心簇样本不足9，跳过")
        continue

    # 预测所有核心样本的屏幕坐标
    X_all = poly.transform(df_core[['vx', 'vy']])
    df_core['pred_screen_x'] = model_x.predict(X_all)
    df_core['pred_screen_y'] = model_y.predict(X_all)

    # 预测范围
    print(f"\n  预测屏幕坐标范围:")
    print(f"    X: [{df_core['pred_screen_x'].min():.1f}, {df_core['pred_screen_x'].max():.1f}]")
    print(f"    Y: [{df_core['pred_screen_y'].min():.1f}, {df_core['pred_screen_y'].max():.1f}]")

    # 计算各校准点附近的映射误差
    point_errors = []
    for i, (pccr_ref, screen_true) in enumerate(zip(CALIB_PCCR, SCREEN_POINTS)):
        distances = np.sqrt((df_core['vx'] - pccr_ref[0]) ** 2 + (df_core['vy'] - pccr_ref[1]) ** 2)
        nearest_idx = distances.argsort()[:min(50, len(df_core))]

        pred_x_mean = df_core.iloc[nearest_idx]['pred_screen_x'].mean()
        pred_y_mean = df_core.iloc[nearest_idx]['pred_screen_y'].mean()

        error_euc = np.sqrt((pred_x_mean - screen_true[0]) ** 2 + (pred_y_mean - screen_true[1]) ** 2)
        point_errors.append(error_euc)

        print(
            f"    点{i + 1} ({screen_true[0]},{screen_true[1]}): 预测({pred_x_mean:.1f},{pred_y_mean:.1f}) 误差={error_euc:.2f}px")

    avg_error = np.mean(point_errors)
    max_error = np.max(point_errors)

    print(f"\n  📊 统计结果:")
    print(f"    平均欧氏误差: {avg_error:.2f} px")
    print(f"    最大欧氏误差: {max_error:.2f} px")

    results_summary.append({
        '算法': algo_name,
        '平均欧氏误差(px)': round(avg_error, 2),
        '最大误差(px)': round(max_error, 2),
        '预测X范围': f"[{df_core['pred_screen_x'].min():.0f}, {df_core['pred_screen_x'].max():.0f}]",
        '预测Y范围': f"[{df_core['pred_screen_y'].min():.0f}, {df_core['pred_screen_y'].max():.0f}]"
    })

# =========================================================
# 4. 输出最终对比表格
# =========================================================
print("\n" + "=" * 80)
print("表5.9 四种算法映射后屏幕坐标误差对比（容忍半径=10px）")
print("=" * 80)

if results_summary:
    print(f"\n{'算法':<16} {'平均欧氏误差(px)':<20} {'最大误差(px)':<15} {'预测X范围':<25} {'预测Y范围':<25}")
    print("-" * 90)
    for r in results_summary:
        print(
            f"{r['算法']:<16} {r['平均欧氏误差(px)']:<20} {r['最大误差(px)']:<15} {r['预测X范围']:<25} {r['预测Y范围']:<25}")

    # 保存结果
    summary_df = pd.DataFrame(results_summary)
    summary_df.to_csv(os.path.join(PROJECT_ROOT, "results/mapping_errors_comparison.csv"), index=False)
    print(f"\n✅ 结果已保存: results/mapping_errors_comparison.csv")
else:
    print("没有成功处理任何算法")

print("\n" + "=" * 80)