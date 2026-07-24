"""
统一生成九点校准映射图（分被试版）
每个被试单独生成一张九点校准图，带注视点轨迹线，按image_id顺序连线
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
import os
import re

# =========================================================
# 自动获取项目根目录
# =========================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))

# =========================================================
# 路径配置
# =========================================================
CR_CSV_PATH = os.path.join(PROJECT_ROOT, "data/processed/test_set_with_cr.csv")
ALGO_CSV_PATH = os.path.join(PROJECT_ROOT, "results/yolo_predictions.csv")

# 输出图片保存路径
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results/nine_point_maps")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 要处理的被试列表
SUBJECTS = ["S02", "S03", "S04", "S05"]

# =========================================================
# 正确的校准数据（表5.7的对应关系）
# =========================================================
CALIB_PCCR = np.array([
    [5.24, -24.76],    # 点1: (480, 270) 左上
    [26.58, -16.57],   # 点2: (960, 270) 中上
    [47.55, -21.48],   # 点3: (1440, 270) 右上
    [-14.71, -14.84],  # 点4: (480, 540) 左中
    [9.16, 9.76],      # 点5: (960, 540) 中心
    [50.64, -1.90],    # 点6: (1440, 540) 右中
    [-18.95, 6.60],    # 点7: (480, 810) 左下
    [31.24, 15.16],    # 点8: (960, 810) 中下
    [94.33, 4.74],     # 点9: (1440, 810) 右下
])

SCREEN_POINTS = np.array([
    [480, 270], [960, 270], [1440, 270],
    [480, 540], [960, 540], [1440, 540],
    [480, 810], [960, 810], [1440, 810],
])

# =========================================================
# 核心函数
# =========================================================

def load_and_merge(cr_csv, algo_csv):
    """加载并合并CR数据和算法检测结果"""
    df_cr = pd.read_csv(cr_csv)
    df_algo = pd.read_csv(algo_csv)

    df = df_cr[['image_id', 'cr_point1_x', 'cr_point1_y']].copy()
    df = df.merge(df_algo[['image_id', 'pred_cx', 'pred_cy']], on='image_id', how='inner')

    df['vx'] = df['pred_cx'] - df['cr_point1_x']
    df['vy'] = df['pred_cy'] - df['cr_point1_y']

    df = df.dropna(subset=['vx', 'vy'])
    df = df[(df['vx'] != 0) & (df['vy'] != 0)]

    # 提取被试信息（从image_id中提取 S02、S03 等）
    df['subject'] = df['image_id'].apply(lambda x: re.search(r'(S\d{2})', str(x)).group(1) if re.search(r'(S\d{2})', str(x)) else None)
    df = df.dropna(subset=['subject'])

    print(f"总有效样本: {len(df)}")
    return df

def run_mapping_for_subject(df_subject, subject_name):
    """对单个被试运行映射并生成九点校准图（带轨迹线，按image_id排序连线）"""
    if len(df_subject) < 50:
        print(f"[{subject_name}] 样本不足 ({len(df_subject)} 个)，跳过")
        return

    print(f"\n========== 处理 {subject_name} (样本数: {len(df_subject)}) ==========")

    # DBSCAN剔除噪声（对该被试单独做）
    pccr = df_subject[['vx', 'vy']].values
    db = DBSCAN(eps=15, min_samples=5).fit(pccr)
    core_mask = (db.labels_ != -1)
    df_core = df_subject[core_mask].copy()
    print(f"  核心簇: {len(df_core)} / {len(df_subject)}")

    if len(df_core) < 9:
        print(f"  核心簇不足9个样本，跳过")
        return

    # 训练映射模型（使用正确的校准点）
    poly = PolynomialFeatures(degree=2, include_bias=True)
    X_calib = poly.fit_transform(CALIB_PCCR)

    model_x = Ridge(alpha=1e-4).fit(X_calib, SCREEN_POINTS[:, 0])
    model_y = Ridge(alpha=1e-4).fit(X_calib, SCREEN_POINTS[:, 1])

    # 预测所有核心样本的屏幕坐标
    X_all = poly.transform(df_core[['vx', 'vy']])
    df_core['pred_x'] = model_x.predict(X_all)
    df_core['pred_y'] = model_y.predict(X_all)

    # 按image_id排序（恢复时间顺序）
    df_core_sorted = df_core.sort_values('image_id')
    pred_x_ordered = df_core_sorted['pred_x'].values
    pred_y_ordered = df_core_sorted['pred_y'].values

    # 输出映射系数
    print(f"\n========== {subject_name} 二阶多项式映射系数 ==========")
    print("X方向: X = {:.4f} + {:.4f}·vx + {:.4f}·vy + {:.4f}·vx·vy + {:.4f}·vx² + {:.4f}·vy²".format(
        model_x.intercept_, *model_x.coef_.flatten()))
    print("Y方向: Y = {:.4f} + {:.4f}·vx + {:.4f}·vy + {:.4f}·vx·vy + {:.4f}·vx² + {:.4f}·vy²".format(
        model_y.intercept_, *model_y.coef_.flatten()))

    print(f"\n预测屏幕坐标范围:")
    print(f"  X: [{df_core['pred_x'].min():.1f}, {df_core['pred_x'].max():.1f}]")
    print(f"  Y: [{df_core['pred_y'].min():.1f}, {df_core['pred_y'].max():.1f}]")

    # =========================================================
    # 绘图
    # =========================================================
    fig, ax = plt.subplots(figsize=(14, 10))

    # 屏幕外背景
    ax.set_facecolor('#2a2a2a')
    ax.set_xlim(-400, 2320)
    ax.set_ylim(1180, -100)

    # 屏幕区域
    screen_rect = patches.Rectangle((0, 0), 1920, 1080,
                                     facecolor='#e8e8e8', edgecolor='#333333',
                                     linewidth=2, linestyle='-', zorder=0)
    ax.add_patch(screen_rect)

    # 四角标注
    ax.text(0, 0, '(0,0)', fontsize=9, ha='right', va='bottom', color='#666666')
    ax.text(1920, 0, '(1920,0)', fontsize=9, ha='left', va='bottom', color='#666666')
    ax.text(0, 1080, '(0,1080)', fontsize=9, ha='right', va='top', color='#666666')
    ax.text(1920, 1080, '(1920,1080)', fontsize=9, ha='left', va='top', color='#666666')

    # 画注视点轨迹线（按时间顺序连线，黄色高亮）
    ax.plot(pred_x_ordered, pred_y_ordered,
            color='yellow', linewidth=2.5, alpha=0.8,
            label='Gaze trajectory (time-ordered)', zorder=1)

    # 预测注视点（蓝色散点，半透明）
    ax.scatter(df_core['pred_x'], df_core['pred_y'],
               c='#1f77b4', alpha=0.3, s=8, label='Predicted gaze points', zorder=1)

    # 起点标记（绿色圆点）
    ax.scatter(pred_x_ordered[0], pred_y_ordered[0],
               c='#00FF00', s=180, marker='o', edgecolors='white', linewidth=2,
               label='Start point', zorder=3)

    # 终点标记（红色方块）
    ax.scatter(pred_x_ordered[-1], pred_y_ordered[-1],
               c='#FF0000', s=180, marker='s', edgecolors='white', linewidth=2,
               label='End point', zorder=3)

    # 9个校准点（黄色圆点）
    ax.scatter(SCREEN_POINTS[:,0], SCREEN_POINTS[:,1],
               c='#ffaa33', s=250, marker='o', edgecolors='#cc8800', linewidth=2,
               label='Calibration points (9 points)', zorder=2)

    # 标注校准点编号
    for i, (x, y) in enumerate(SCREEN_POINTS):
        ax.annotate(str(i+1), (x, y), textcoords="offset points",
                   xytext=(0, 15), ha='center', fontsize=11, fontweight='bold', color='#cc8800')

    # 屏幕指示文字
    ax.text(960, 1120, 'Screen Area (1920 × 1080)', fontsize=11,
            ha='center', color='#888888', style='italic')

    ax.set_xlabel('Screen X (pixels)', fontsize=12)
    ax.set_ylabel('Screen Y (pixels)', fontsize=12)
    ax.set_title(f'{subject_name} Nine-Point Calibration Mapping with Trajectory',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.5, zorder=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    out_path = os.path.join(OUTPUT_DIR, f"{subject_name}_nine_point_map_with_trajectory.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#2a2a2a')
    plt.close()
    print(f"\n✅ 图片已保存: {out_path}")

# =========================================================
# 主程序
# =========================================================
if __name__ == "__main__":
    print(f"光斑数据: {CR_CSV_PATH}")
    print(f"算法结果: {ALGO_CSV_PATH}")

    if not os.path.exists(CR_CSV_PATH):
        print(f"错误: 找不到 {CR_CSV_PATH}")
        exit(1)
    if not os.path.exists(ALGO_CSV_PATH):
        print(f"错误: 找不到 {ALGO_CSV_PATH}")
        exit(1)

    # 加载数据
    df = load_and_merge(CR_CSV_PATH, ALGO_CSV_PATH)

    # 对每个被试分别处理
    for subject in SUBJECTS:
        df_subject = df[df['subject'] == subject].copy()
        run_mapping_for_subject(df_subject, subject)

    print(f"\n🎉 全部完成！图片保存在: {OUTPUT_DIR}/")