"""
为清洗后的数据添加条件标签
基于离心率进行分组：normal / head_pose
"""

import pandas as pd
import os

# 加载清洗后的数据
ANALYSIS_DIR = "/data/analysis/updatedata"
df = pd.read_csv(os.path.join(ANALYSIS_DIR, "cockpit_feature_analysis.csv"))

# 定义分组函数
def assign_condition(eccentricity):
    if eccentricity < 0.5:
        return 'normal'
    elif eccentricity >= 0.6:
        return 'head_pose'
    else:
        return 'transition'  # 过渡区域，暂不用于测试

# 添加条件列
df['condition'] = df['eccentricity'].apply(assign_condition)

# 统计各条件数量
print("条件分布:")
print(df['condition'].value_counts())

# 查看过渡区域样本数
transition_count = len(df[df['condition'] == 'transition'])
print(f"\n过渡区域(0.5-0.6): {transition_count} 张")

# 保存带条件标签的数据
df.to_csv(os.path.join(ANALYSIS_DIR, "cockpit_feature_analysis_labeled.csv"), index=False)
print(f"\n✅ 已保存: {ANALYSIS_DIR}/cockpit_feature_analysis_labeled.csv")

# 查看各被试的条件分布
print("\n各被试条件分布:")
print(pd.crosstab(df['subject'], df['condition']))
