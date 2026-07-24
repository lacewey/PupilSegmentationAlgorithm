"""
单张图片随机测试脚本 - 三个独立窗口
功能：从测试集中随机选择一张图片，调用三种传统算法进行检测，
      每个算法单独弹出一个窗口显示结果
"""

import os
import cv2
import sys
import numpy as np
import pandas as pd
import random

# 添加项目路径
sys.path.append("D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/src/preprocessing")

# 导入三个传统算法的检测函数
from detect_pupil_ellipse import detect_pupil_ellipse
from detect_pupil_threshold import detect_pupil_threshold
from detect_radial_symmetry import detect_pupil_rst

# =========================================================
# 路径配置
# =========================================================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
TEST_CSV = os.path.join(PROJECT_ROOT, "data/processed/test_set.csv")


def load_test_set():
    """加载测试集"""
    return pd.read_csv(TEST_CSV)


def get_json_path(img_path):
    """根据图像路径获取对应的JSON标注路径"""
    return img_path.replace('images', 'labels').replace('.jpg', '.json')


def draw_result_single(image, pred_center, true_center, algo_name, color):
    """
    绘制单个算法的检测结果
    参数:
        image: 原始图像
        pred_center: 预测中心坐标(x,y)或None
        true_center: 真值中心坐标(x,y)
        algo_name: 算法名称（英文）
        color: 预测点的颜色(BGR)
    返回:
        绘制后的图像
    """
    result = image.copy()

    # 1. 绘制真值（红色大圆）
    if true_center:
        cv2.circle(result, true_center, 8, (0, 0, 255), -1)
        cv2.circle(result, true_center, 10, (255, 255, 255), 2)
        cv2.putText(result, "GT", (true_center[0] + 12, true_center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 2. 绘制预测结果
    if pred_center:
        cv2.circle(result, pred_center, 6, color, -1)
        cv2.circle(result, pred_center, 8, (255, 255, 255), 1)
        cv2.putText(result, algo_name, (pred_center[0] + 12, pred_center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 计算误差
        error = np.sqrt((pred_center[0] - true_center[0])**2 + (pred_center[1] - true_center[1])**2)
        error_text = f"Error: {error:.1f} px"
        cv2.putText(result, error_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(result, "Detection Failed", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 3. 显示真值信息
    cv2.putText(result, f"Ground Truth: ({true_center[0]}, {true_center[1]})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 4. 显示算法名称标题
    title = f"Algorithm: {algo_name}"
    cv2.putText(result, title, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return result


def main():
    print("=" * 60)
    print("Single Image Random Test - Three Windows")
    print("=" * 60)

    # 1. 加载测试集
    df = load_test_set()
    print(f"Test set size: {len(df)} images")

    # 2. 随机选择一张图片
    idx = random.randint(0, len(df) - 1)
    row = df.iloc[idx]
    img_path = row['image_path']
    true_cx = int(row['pupil_center_x'])
    true_cy = int(row['pupil_center_y'])
    condition = row.get('condition', 'unknown')

    print(f"\nSelected image:")
    print(f"  Index: {idx}")
    print(f"  Image: {os.path.basename(img_path)}")
    print(f"  Condition: {condition}")
    print(f"  Ground Truth: ({true_cx}, {true_cy})")

    # 3. 读取图像
    image = cv2.imread(img_path)
    if image is None:
        print(f"ERROR: Cannot read image: {img_path}")
        return

    # 调整图像大小以便显示（可选）
    h, w = image.shape[:2]
    if w > 1000:
        scale = 1000 / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        image = cv2.resize(image, (new_w, new_h))
        true_cx = int(true_cx * scale)
        true_cy = int(true_cy * scale)

    # 获取JSON路径
    json_path = get_json_path(img_path)
    true_center = (true_cx, true_cy)

    # 存储结果
    results = []

    # 4. 椭圆拟合
    print("\nRunning Ellipse Fitting...")
    pred_center = None
    try:
        center, success, _, _ = detect_pupil_ellipse(image, visualize=False)
        if success and center is not None:
            pred_center = (int(center[0]), int(center[1]))
            error = np.sqrt((pred_center[0]-true_cx)**2 + (pred_center[1]-true_cy)**2)
            print(f"  SUCCESS: {pred_center}  Error={error:.2f}px")
        else:
            print(f"  FAILED")
    except Exception as e:
        print(f"  ERROR: {e}")

    img1 = draw_result_single(image, pred_center, true_center, "Ellipse Fitting", (255, 0, 0))
    results.append(("Ellipse Fitting", img1))

    # 5. 阈值分割
    print("\nRunning Threshold Segmentation...")
    pred_center = None
    try:
        center, success, _, _ = detect_pupil_threshold(image, json_path, visualize=False)
        if success and center is not None:
            pred_center = (int(center[0]), int(center[1]))
            error = np.sqrt((pred_center[0]-true_cx)**2 + (pred_center[1]-true_cy)**2)
            print(f"  SUCCESS: {pred_center}  Error={error:.2f}px")
        else:
            print(f"  FAILED")
    except Exception as e:
        print(f"  ERROR: {e}")

    img2 = draw_result_single(image, pred_center, true_center, "Threshold", (0, 255, 0))
    results.append(("Threshold", img2))

    # 6. 径向对称变换
    print("\nRunning Radial Symmetry Transform...")
    pred_center = None
    try:
        center, success, _, _ = detect_pupil_rst(image, json_path, visualize=False)
        if success and center is not None:
            pred_center = (int(center[0]), int(center[1]))
            error = np.sqrt((pred_center[0]-true_cx)**2 + (pred_center[1]-true_cy)**2)
            print(f"  SUCCESS: {pred_center}  Error={error:.2f}px")
        else:
            print(f"  FAILED")
    except Exception as e:
        print(f"  ERROR: {e}")

    img3 = draw_result_single(image, pred_center, true_center, "Radial Symmetry", (0, 255, 255))
    results.append(("Radial Symmetry", img3))

    # 7. 弹出三个窗口
    print("\n" + "=" * 60)
    print("Displaying three windows...")
    print("Press any key on each window to close")
    print("=" * 60)

    for name, img in results:
        window_name = f"{name} - {condition}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1000, 800)
        cv2.imshow(window_name, img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\nDone!")


if __name__ == "__main__":
    main()