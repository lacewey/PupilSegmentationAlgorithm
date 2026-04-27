"""
阈值分割瞳孔检测算法
原理：瞳孔是图像中最暗的区域，设定阈值提取暗区域，计算质心
约束：只在pupil_contour框内搜索
"""

import cv2
import numpy as np
import time
import json
import os


def load_pupil_bbox(json_path):
    """从JSON标注中加载瞳孔边界框"""
    if not os.path.exists(json_path):
        return None
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for shape in data.get('shapes', []):
        if shape['label'] == 'pupil_contour':
            points = shape['points']
            if len(points) >= 2:
                x1, y1 = points[0]
                x2, y2 = points[1]
                return (int(min(x1, x2)), int(min(y1, y2)),
                        int(max(x1, x2)), int(max(y1, y2)))
    return None


def detect_pupil_threshold(image, json_path=None, visualize=False):
    """
    阈值分割检测瞳孔中心

    参数:
        image: 输入图像 (BGR格式)
        json_path: 标注文件路径（用于获取pupil_contour框）
        visualize: 是否返回可视化图像

    返回:
        center: (cx, cy) 瞳孔中心坐标
        success: bool
        elapsed_time: float
        vis_img: 可视化图像
    """
    start_time = time.time()
    vis_img = None

    # 1. 加载瞳孔边界框（必须在框内搜索）
    bbox = None
    if json_path and os.path.exists(json_path):
        bbox = load_pupil_bbox(json_path)

    if bbox is None:
        return (None, None), False, (time.time() - start_time) * 1000, None

    x1, y1, x2, y2 = bbox

    # 2. 灰度化
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 3. 只在框内处理，裁剪出ROI
    roi = gray[y1:y2, x1:x2].copy()

    # 4. 高斯滤波去噪
    roi = cv2.GaussianBlur(roi, (5, 5), 0)

    # 5. 阈值分割：取最暗的30%像素作为瞳孔区域
    # 方法：计算ROI的灰度直方图，取累积分布20%处的阈值
    hist = cv2.calcHist([roi], [0], None, [256], [0, 256])
    hist = hist.flatten()
    cumsum = np.cumsum(hist)
    total_pixels = roi.size

    # 找到累积占比20%对应的灰度值（瞳孔约占总面积的20%）
    threshold_value = 0
    for i in range(256):
        if cumsum[i] / total_pixels >= 0.2:
            threshold_value = i
            break

    # 二值化：小于阈值的为瞳孔
    _, binary = cv2.threshold(roi, threshold_value, 255, cv2.THRESH_BINARY_INV)

    # 6. 形态学操作（去除噪点）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 7. 找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return (None, None), False, (time.time() - start_time) * 1000, None

    # 8. 取面积最大的轮廓
    largest_contour = max(contours, key=cv2.contourArea)

    # 9. 计算质心
    M = cv2.moments(largest_contour)
    if M['m00'] == 0:
        return (None, None), False, (time.time() - start_time) * 1000, None

    roi_cx = int(M['m10'] / M['m00'])
    roi_cy = int(M['m01'] / M['m00'])

    # 转换回原图坐标
    center = (x1 + roi_cx, y1 + roi_cy)

    elapsed_time = (time.time() - start_time) * 1000

    # 10. 可视化
    if visualize:
        vis_img = image.copy()
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.circle(vis_img, center, 3, (0, 0, 255), -1)
        # 在ROI位置显示二值图
        h, w = binary.shape
        binary_vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        vis_img[y1:y1 + h, x1:x1 + w] = cv2.addWeighted(vis_img[y1:y1 + h, x1:x1 + w], 0.5, binary_vis, 0.5, 0)

    return center, True, elapsed_time, vis_img


# 测试代码
if __name__ == "__main__":
    import pandas as pd

    OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
    test_set_path = os.path.join(OUTPUT_DIR, "test_set.csv")

    if not os.path.exists(test_set_path):
        print("请先运行预处理脚本生成 test_set.csv")
        exit(1)

    test_set = pd.read_csv(test_set_path)

    # 测试第一张图
    first_row = test_set.iloc[0]
    img_path = first_row['image_path']
    json_path = img_path.replace('images', 'labels').replace('.jpg', '.json')

    print(f"读取图像: {img_path}")
    image = cv2.imread(img_path)

    if image is None:
        print("无法读取图像")
        exit(1)

    center, success, elapsed, vis = detect_pupil_threshold(image, json_path, visualize=True)

    print(f"图像: {first_row['image_id']}")
    print(f"检测成功: {success}")
    print(f"瞳孔中心: {center}")
    print(f"真值: ({first_row['pupil_center_x']:.0f}, {first_row['pupil_center_y']:.0f})")
    print(f"处理时间: {elapsed:.2f} ms")

    if vis is not None:
        cv2.imshow("Threshold Segmentation", vis)
        print("按任意键关闭...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()