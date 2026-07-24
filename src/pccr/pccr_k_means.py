"""
完整代码：DBSCAN剔除噪声 + K-means聚类 + 按位置排序建立对应关系
"""

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans

# 1. 加载数据
df = pd.read_csv("D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed/test_set_with_cr.csv")

# 2. 计算PCCR
df['vx'] = df['pupil_center_x'] - df['cr_point1_x']
df['vy'] = df['pupil_center_y'] - df['cr_point1_y']
df = df.dropna(subset=['vx', 'vy'])
df = df[(df['vx'] != 0) & (df['vy'] != 0)]

# 3. DBSCAN剔除噪声
pccr = df[['vx', 'vy']].values
db = DBSCAN(eps=15, min_samples=5).fit(pccr)
df_core = df[db.labels_ != -1]

# 4. K-means聚类
kmeans = KMeans(n_clusters=9, random_state=42, n_init=10)
kmeans.fit(df_core[['vx', 'vy']])
cluster_centers = kmeans.cluster_centers_

# 5. 按位置排序（左上→右上→左下→右下）
# 计算每个中心的"位置得分"：vx越小越左，vy越小越上
scores = []
for i, center in enumerate(cluster_centers):
    # 左：vx小，上：vy小
    score_x = center[0]  # 越小越左
    score_y = center[1]  # 越小越上
    scores.append((i, score_x, score_y))

# 按vx排序分三组（左、中、右）
sorted_by_vx = sorted(scores, key=lambda x: x[1])  # 按vx升序
left_group = sorted_by_vx[0:3]    # vx最小的3个 → 左边（X=480）
mid_group = sorted_by_vx[3:6]     # vx中间的3个 → 中间（X=960）
right_group = sorted_by_vx[6:9]   # vx最大的3个 → 右边（X=1440）

# 每组内按vy排序（上、中、下）
left_group_sorted = sorted(left_group, key=lambda x: x[2])   # 按vy升序
mid_group_sorted = sorted(mid_group, key=lambda x: x[2])
right_group_sorted = sorted(right_group, key=lambda x: x[2])

# 6. 构建对应关系（顺序：左上、中上、右上、左中、中心、右中、左下、中下、右下）
ordered_centers = []
ordered_screens = []

# Y坐标顺序：上(270)、中(540)、下(810)
y_coords = [270, 540, 810]
x_coords = [480, 960, 1440]

for y_idx, y in enumerate(y_coords):
    for x_idx, x in enumerate(x_coords):
        ordered_screens.append([x, y])

        # 获取对应的中心
        if x_idx == 0:  # 左边
            center_info = left_group_sorted[y_idx]
        elif x_idx == 1:  # 中间
            center_info = mid_group_sorted[y_idx]
        else:  # 右边
            center_info = right_group_sorted[y_idx]

        center_idx = center_info[0]
        ordered_centers.append(cluster_centers[center_idx])

# 7. 输出结果
print("\n" + "="*60)
print("正确的对应关系（按屏幕位置排序）")
print("="*60)

print("\nCALIB_PCCR = np.array([")
for i, center in enumerate(ordered_centers):
    print(f"    [{center[0]:7.2f}, {center[1]:7.2f}],  # 点{i+1}: ({ordered_screens[i][0]}, {ordered_screens[i][1]})")
print("])")

print("\nSCREEN_POINTS = np.array([")
for i, screen in enumerate(ordered_screens):
    print(f"    [{screen[0]}, {screen[1]}],  # 点{i+1}")
print("])")

# 8. 验证映射
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

poly = PolynomialFeatures(degree=2, include_bias=True)
X_calib = poly.fit_transform(np.array(ordered_centers))
model_x = Ridge(alpha=1e-4).fit(X_calib, np.array(ordered_screens)[:, 0])
model_y = Ridge(alpha=1e-4).fit(X_calib, np.array(ordered_screens)[:, 1])

pred_x = model_x.predict(X_calib)
pred_y = model_y.predict(X_calib)
self_error = np.mean(np.sqrt((pred_x - np.array(ordered_screens)[:, 0])**2 +
                              (pred_y - np.array(ordered_screens)[:, 1])**2))

print(f"\n✅ 映射自洽误差: {self_error:.2f} px")

# 9. 保存
output_df = pd.DataFrame({
    'point_id': range(1, 10),
    'screen_x': [s[0] for s in ordered_screens],
    'screen_y': [s[1] for s in ordered_screens],
    'pccr_vx': [c[0] for c in ordered_centers],
    'pccr_vy': [c[1] for c in ordered_centers]
})
output_df.to_csv("D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/src/pccr/results/calibration_points.csv", index=False)
print("\n✅ 已保存: src/pccr/results/calibration_points.csv")