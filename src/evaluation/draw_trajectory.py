import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================== 配置 ====================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
IMAGE_BASE = os.path.join(PROJECT_ROOT, "data/raw/eyetracking_datasets")
TRUTH_CSV = os.path.join(PROJECT_ROOT, "data/processed/ground_truth.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results/trajectory")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUBJECTS = ["S02", "S03", "S04", "S05"]

# ==============================================

df_truth = pd.read_csv(TRUTH_CSV)
print(f"✅ 加载真值 {len(df_truth)} 条")

for sub in SUBJECTS:
    print(f"\n📹 处理 {sub}...")

    # 图片在 images 子文件夹里
    img_folder = os.path.join(IMAGE_BASE, sub, "images")
    if not os.path.exists(img_folder):
        print(f"  ❌ 图片文件夹不存在: {img_folder}")
        continue

    img_files = [f for f in os.listdir(img_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    img_files.sort()

    if not img_files:
        print(f"  ❌ 没有图片")
        continue

    # 取真值（假设 image_id 列是文件名）
    points = []
    for img_name in img_files:
        match = df_truth[df_truth['image_id'] == img_name]
        if len(match) > 0:
            cx = match.iloc[0]['pupil_center_x']
            cy = match.iloc[0]['pupil_center_y']
            points.append((cx, cy))

    if len(points) < 10:
        print(f"  ⚠️ 只有 {len(points)} 个点有真值，跳过")
        continue

    # 背景图
    bg_path = os.path.join(img_folder, img_files[0])
    bg = cv2.imread(bg_path)
    if bg is None:
        print(f"  ❌ 无法读取背景图: {bg_path}")
        continue
    bg_rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(bg_rgb, alpha=0.5)

    points_array = np.array(points)
    ax.plot(points_array[:, 0], points_array[:, 1], 'y-', linewidth=1.5, alpha=0.8)
    ax.scatter(points_array[:, 0], points_array[:, 1], c='yellow', s=8, alpha=0.7)

    ax.set_title(f'{sub} 瞳孔中心运动轨迹', fontsize=14)
    ax.axis('off')

    out_path = os.path.join(OUTPUT_DIR, f"{sub}_trajectory.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  ✅ 轨迹图已保存: {out_path}")
    print(f"     点数: {len(points)}")

print("\n✅ 全部完成！")