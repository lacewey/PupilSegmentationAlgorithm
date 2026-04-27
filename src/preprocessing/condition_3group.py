"""
三分组均衡测试集构建
每类采样700张：normal / transition / head_pose
总计2,100张测试图像
"""

import pandas as pd
import numpy as np
import os
from sklearn.utils import shuffle

# =========================================================
# 路径配置
# =========================================================
ANALYSIS_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/analysis/updatedata"
OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 加载数据
df = pd.read_csv(os.path.join(ANALYSIS_DIR, "cockpit_feature_analysis_labeled.csv"))
print(f"总样本数: {len(df)}")

# =========================================================
# 定义三分组
# =========================================================
def assign_condition_3group(eccentricity):
    if eccentricity < 0.5:
        return 'normal'
    elif eccentricity < 0.6:
        return 'transition'
    else:
        return 'head_pose'

df['condition'] = df['eccentricity'].apply(assign_condition_3group)

# 统计
print("\n三分组分布:")
print(df['condition'].value_counts())

# =========================================================
# 均衡采样（每类700张）
# =========================================================
SAMPLE_SIZE = 700
test_records = []

print(f"\n采样策略: 每类 {SAMPLE_SIZE} 张")

for condition in ['normal', 'transition', 'head_pose']:
    condition_df = df[df['condition'] == condition]
    available = len(condition_df)

    if available >= SAMPLE_SIZE:
        sampled = condition_df.sample(n=SAMPLE_SIZE, random_state=42)
        print(f"  {condition}: 可用 {available} 张 → 采样 {SAMPLE_SIZE} 张")
    else:
        # 如果不足，全部使用并重复采样补充
        sampled = condition_df
        need = SAMPLE_SIZE - available
        if need > 0:
            # 从可用样本中有放回地补充
            supplement = condition_df.sample(n=need, replace=True, random_state=42)
            sampled = pd.concat([sampled, supplement])
        print(f"  {condition}: 可用 {available} 张 → 采样 {len(sampled)} 张（不足，已补充）")

    test_records.append(sampled)

# 合并并打乱
test_set = pd.concat(test_records).reset_index(drop=True)
test_set = shuffle(test_set, random_state=42).reset_index(drop=True)

print(f"\n{'='*50}")
print(f"最终测试集:")
print(f"{'='*50}")
print(f"总计: {len(test_set)} 张")
print(f"  normal: {len(test_set[test_set['condition'] == 'normal'])} 张")
print(f"  transition: {len(test_set[test_set['condition'] == 'transition'])} 张")
print(f"  head_pose: {len(test_set[test_set['condition'] == 'head_pose'])} 张")

# =========================================================
# 各被试分布
# =========================================================
print(f"\n各被试分布:")
pivot_table = test_set.groupby(['subject', 'condition']).size().unstack(fill_value=0)
print(pivot_table)

# =========================================================
# 保存测试集
# =========================================================
# 保存完整CSV
test_set.to_csv(os.path.join(OUTPUT_DIR, "test_set.csv"), index=False)
print(f"\n✅ 测试集已保存: {OUTPUT_DIR}/test_set.csv")

# 保存真值（用于评估）
ground_truth = test_set[['image_id', 'subject', 'pupil_center_x', 'pupil_center_y', 'condition']]
ground_truth.to_csv(os.path.join(OUTPUT_DIR, "ground_truth.csv"), index=False)
print(f"✅ 真值已保存: {OUTPUT_DIR}/ground_truth.csv")

# 保存图像路径列表
with open(os.path.join(OUTPUT_DIR, "test_image_paths.txt"), 'w') as f:
    for path in test_set['image_path']:
        f.write(f"{path}\n")
print(f"✅ 图像路径已保存: {OUTPUT_DIR}/test_image_paths.txt")

# =========================================================
# 生成测试集摘要报告
# =========================================================
report = f"""
========================================
三分组均衡测试集构建报告
========================================
【采样策略】
  每类目标: {SAMPLE_SIZE} 张
  总计: {SAMPLE_SIZE * 3} 张

【测试集规模】
  总计: {len(test_set)} 张
  normal: {len(test_set[test_set['condition'] == 'normal'])} 张
  transition: {len(test_set[test_set['condition'] == 'transition'])} 张
  head_pose: {len(test_set[test_set['condition'] == 'head_pose'])} 张

【离心率范围】
  normal: {test_set[test_set['condition'] == 'normal']['eccentricity'].min():.3f} - {test_set[test_set['condition'] == 'normal']['eccentricity'].max():.3f}
  transition: {test_set[test_set['condition'] == 'transition']['eccentricity'].min():.3f} - {test_set[test_set['condition'] == 'transition']['eccentricity'].max():.3f}
  head_pose: {test_set[test_set['condition'] == 'head_pose']['eccentricity'].min():.3f} - {test_set[test_set['condition'] == 'head_pose']['eccentricity'].max():.3f}

【亮度范围】
  normal: {test_set[test_set['condition'] == 'normal']['brightness'].min():.1f} - {test_set[test_set['condition'] == 'normal']['brightness'].max():.1f}
  transition: {test_set[test_set['condition'] == 'transition']['brightness'].min():.1f} - {test_set[test_set['condition'] == 'transition']['brightness'].max():.1f}
  head_pose: {test_set[test_set['condition'] == 'head_pose']['brightness'].min():.1f} - {test_set[test_set['condition'] == 'head_pose']['brightness'].max():.1f}

【各被试分布】
{pivot_table.to_string()}
========================================
"""

with open(os.path.join(OUTPUT_DIR, "test_set_report.txt"), 'w', encoding='utf-8') as f:
    f.write(report)
print("\n" + report)

# =========================================================
# 验证：检查是否有重复图像
# =========================================================
duplicates = test_set[test_set.duplicated(subset=['image_path'], keep=False)]
if len(duplicates) > 0:
    print(f"\n⚠️ 警告: 发现 {len(duplicates)} 张重复图像")
    print(duplicates[['subject', 'image_id', 'condition']])
else:
    print("\n✅ 无重复图像，测试集有效")