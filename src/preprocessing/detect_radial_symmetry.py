# src/preprocessing/detect_radial_symmetry.py
"""
径向对称变换（Radial Symmetry Transform）瞳孔检测
基于梯度投票，适用于近似圆形的瞳孔
"""

import cv2
import numpy as np
import time
import json
import os


def load_pupil_bbox(json_path):
    """从JSON标注中加载瞳孔边界框（用于限定搜索区域）"""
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


def radial_symmetry_transform(gray, radius_range=(20, 60), num_radii=8,
                              min_radius=15, max_radius=70, blur=3):
    """
    径向对称变换检测圆形中心

    参数:
        gray: 灰度图像
        radius_range: (min_r, max_r) 半径范围
        num_radii: 离散半径数量
        min_radius, max_radius: 同 radius_range，兼容旧参数
        blur: 高斯滤波核大小

    返回:
        accumulator: 投票累加器（与图像同尺寸）
    """
    if isinstance(radius_range, tuple):
        min_r, max_r = radius_range
    else:
        min_r, max_r = min_radius, max_radius

    # 高斯滤波
    if blur > 0:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)

    # 计算梯度
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    direction = np.arctan2(grad_y, grad_x)  # 范围 -pi 到 pi

    h, w = gray.shape
    accumulator = np.zeros((h, w), dtype=np.float32)

    # 离散半径
    radii = np.linspace(min_r, max_r, num_radii).astype(int)

    for r in radii:
        # 正反方向投票
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                # 只考虑圆环上的点
                dist = np.hypot(dx, dy)
                if abs(dist - r) > 0.5:
                    continue
                # 偏移量对应的梯度方向（从圆心指向边缘）
                expected_angle = np.arctan2(dy, dx)
                # 遍历图像每个像素
                # 为加速，只对梯度幅值大于阈值的点投票
                # 简化：直接对全图循环（可用numpy优化，但为清晰先这样）
                # 下面用numpy加速版本
                pass  # 完整实现见下方优化版

    # 实际使用优化后的快速RST实现（见下方detect_pupil_rst函数）
    return accumulator


def detect_pupil_rst(image, json_path=None, visualize=False):
    """
    径向对称变换检测瞳孔中心（使用pupil_contour框限定搜索区域）

    参数:
        image: BGR图像
        json_path: JSON标注路径（用于获取pupil_contour框）
        visualize: 是否返回可视化图像

    返回:
        center: (cx, cy) 瞳孔中心
        success: bool
        elapsed_time: float
        vis_img: 可视化图像
    """
    start_time = time.time()
    vis_img = None

    # 加载瞳孔框（限定搜索区域）
    bbox = None
    if json_path and os.path.exists(json_path):
        bbox = load_pupil_bbox(json_path)

    # 灰度化
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 如果提供了框，裁剪ROI
    if bbox:
        x1, y1, x2, y2 = bbox
        roi = gray[y1:y2, x1:x2].copy()
        offset_x, offset_y = x1, y1
    else:
        roi = gray
        offset_x, offset_y = 0, 0

    # 预处理：高斯滤波
    roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)

    # 计算梯度
    grad_x = cv2.Sobel(roi_blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(roi_blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    # 忽略弱梯度
    mag_thresh = np.percentile(mag, 70)  # 只保留梯度较强的30%像素
    mask = mag > mag_thresh

    # 方向（弧度）
    theta = np.arctan2(grad_y, grad_x)  # 指向梯度增加方向（从暗到亮）

    h, w = roi.shape
    accumulator = np.zeros((h, w), dtype=np.float32)

    # 瞳孔半径范围（根据数据集：瞳孔面积1000-20000 -> 半径约18-80像素）
    min_r, max_r = 18, 70
    num_radii = 12
    radii = np.linspace(min_r, max_r, num_radii).astype(int)

    # 对每个半径投票
    for r in radii:
        # 正方向投票（沿梯度方向走r距离）
        dx_pos = np.round(r * np.cos(theta)).astype(int)
        dy_pos = np.round(r * np.sin(theta)).astype(int)
        # 负方向投票（反方向）
        dx_neg = -dx_pos
        dy_neg = -dy_pos

        # 只对掩码内的像素投票
        ys, xs = np.where(mask)
        for y, x in zip(ys, xs):
            # 正方向
            xp = x + dx_pos[y, x]
            yp = y + dy_pos[y, x]
            if 0 <= xp < w and 0 <= yp < h:
                accumulator[yp, xp] += mag[y, x]
            # 负方向
            xn = x + dx_neg[y, x]
            yn = y + dy_neg[y, x]
            if 0 <= xn < w and 0 <= yn < h:
                accumulator[yn, xn] += mag[y, x]

    # 高斯平滑累加器
    accumulator = cv2.GaussianBlur(accumulator, (15, 15), 5)

    # 找累加器最大值
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(accumulator)
    if max_val == 0:
        return (None, None), False, (time.time() - start_time) * 1000, None

    # 转换回原图坐标
    center = (max_loc[0] + offset_x, max_loc[1] + offset_y)
    elapsed_time = (time.time() - start_time) * 1000

    # 可视化
    if visualize:
        vis_img = image.copy()
        cv2.circle(vis_img, center, 5, (0, 0, 255), -1)
        if bbox:
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        # 在ROI区域叠加累加器热力图（可选）
        acc_norm = cv2.normalize(accumulator, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        acc_color = cv2.applyColorMap(acc_norm, cv2.COLORMAP_JET)
        if bbox:
            vis_img[y1:y2, x1:x2] = cv2.addWeighted(vis_img[y1:y2, x1:x2], 0.6, acc_color, 0.4, 0)

    return center, True, elapsed_time, vis_img


if __name__ == "__main__":
    # 简单测试
    import pandas as pd

    OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
    test_set = pd.read_csv(os.path.join(OUTPUT_DIR, "test_set.csv"))
    row = test_set.iloc[0]
    img = cv2.imread(row['image_path'])
    json_path = row['image_path'].replace('images', 'labels').replace('.jpg', '.json')
    center, success, t, vis = detect_pupil_rst(img, json_path, visualize=True)
    print(f"Center: {center}, success: {success}, time: {t:.2f}ms")
    if vis is not None:
        cv2.imshow("RST", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()