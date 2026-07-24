import os
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ==================== 配置 ====================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
IMAGE_BASE = os.path.join(PROJECT_ROOT, "data/raw/eyetracking_datasets")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results/trajectory")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(PROJECT_ROOT, "models/yolo11n_pupil/weights/best.pt")
ZOOM_PADDING = 60
SUBJECTS = ["S02", "S03", "S04", "S05"]
# ==============================================


def get_pupil_center_from_json(json_path):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            if shape.get('label') == 'pupil_center':
                points = shape.get('points', [])
                if points and len(points[0]) >= 2:
                    return points[0][0], points[0][1]
        return None, None
    except Exception as e:
        return None, None


# 加载模型
model = YOLO(MODEL_PATH)
print("✅ 模型加载成功\n")

all_stats = []

for sub in SUBJECTS:
    print(f"处理 {sub}...")

    img_folder = os.path.join(IMAGE_BASE, sub, "images")
    json_folder = os.path.join(IMAGE_BASE, sub, "labels")

    if not os.path.exists(img_folder):
        print(f"  ❌ 图片文件夹不存在: {img_folder}")
        continue
    if not os.path.exists(json_folder):
        print(f"  ❌ JSON文件夹不存在: {json_folder}")
        continue

    img_files = sorted([f for f in os.listdir(img_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    print(f"  图片数: {len(img_files)}")

    pred_points = []
    errors = []
    frame_data = []

    for idx, img_name in enumerate(img_files):
        # 读取真值
        json_name = os.path.splitext(img_name)[0] + ".json"
        json_path = os.path.join(json_folder, json_name)
        true_cx, true_cy = get_pupil_center_from_json(json_path)
        if true_cx is None:
            continue

        # 预测
        img_path = os.path.join(img_folder, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        results = model(img, verbose=False)
        pred_cx, pred_cy = None, None
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            box = results[0].boxes[0]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            pred_cx = int((x1 + x2) / 2)
            pred_cy = int((y1 + y2) / 2)

        if pred_cx is None:
            continue

        error = np.sqrt((pred_cx - true_cx)**2 + (pred_cy - true_cy)**2)
        pred_points.append((pred_cx, pred_cy))
        errors.append(error)
        frame_data.append({
            'frame': idx + 1,
            'pred_x': pred_cx,
            'pred_y': pred_cy,
            'true_x': true_cx,
            'true_y': true_cy,
            'error': error
        })

    print(f"  有效帧: {len(errors)}")

    if len(errors) < 10:
        print(f"  ⚠️ 有效帧不足，跳过\n")
        continue

    avg_err = np.mean(errors)
    median_err = np.median(errors)
    max_err = np.max(errors)
    success_rate = len(errors) / len(img_files) * 100

    print(f"  平均误差: {avg_err:.2f}px")
    print(f"  中位数误差: {median_err:.2f}px")
    print(f"  最大误差: {max_err:.2f}px")
    print(f"  成功率: {success_rate:.2f}%")

    # 保存逐帧数据
    df_frame = pd.DataFrame(frame_data)
    df_frame.to_csv(os.path.join(OUTPUT_DIR, f"{sub}_frame_errors.csv"), index=False)

    # 保存统计
    all_stats.append({
        'subject': sub,
        'total_frames': len(img_files),
        'matched_frames': len(errors),
        'success_rate': success_rate,
        'avg_error': avg_err,
        'median_error': median_err,
        'max_error': max_err
    })

    # 画轨迹图
    pts = np.array(pred_points)
    cx_mean = np.mean(pts[:, 0])
    cy_mean = np.mean(pts[:, 1])

    bg_path = os.path.join(img_folder, img_files[0])
    bg = cv2.imread(bg_path)
    if bg is None:
        print(f"  ❌ 无法读取背景图\n")
        continue

    h, w = bg.shape[:2]
    x_min = max(0, int(cx_mean - ZOOM_PADDING))
    x_max = min(w, int(cx_mean + ZOOM_PADDING))
    y_min = max(0, int(cy_mean - ZOOM_PADDING))
    y_max = min(h, int(cy_mean + ZOOM_PADDING))

    bg_crop = bg[y_min:y_max, x_min:x_max]
    bg_rgb = cv2.cvtColor(bg_crop, cv2.COLOR_BGR2RGB)

    pts_adj = pts - np.array([x_min, y_min])

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(bg_rgb, alpha=0.5)
    ax.plot(pts_adj[:, 0], pts_adj[:, 1], color='#D4A017', linewidth=2, alpha=0.9)
    ax.scatter(pts_adj[:, 0], pts_adj[:, 1], c='#FFD700', s=10, alpha=0.8)

    ax.text(10, 30, f"Avg Error: {avg_err:.2f} px", fontsize=12, color='white',
            bbox=dict(facecolor='black', alpha=0.7))
    ax.text(10, 60, f"Success Rate: {success_rate:.1f}%", fontsize=12, color='white',
            bbox=dict(facecolor='black', alpha=0.7))

    ax.set_title(f'{sub} Pupil Trajectory (YOLO Prediction)', fontsize=14)
    ax.axis('off')

    out_path = os.path.join(OUTPUT_DIR, f"{sub}_trajectory.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 轨迹图: {out_path}\n")

# 保存汇总表
if all_stats:
    df_summary = pd.DataFrame(all_stats)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "summary_stats.csv"), index=False)
    print("\n" + "=" * 50)
    print("汇总统计:")
    print(df_summary.to_string(index=False))
    print("=" * 50)

print("\n✅ 全部完成！")
