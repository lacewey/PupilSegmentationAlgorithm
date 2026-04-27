"""
基础版椭圆拟合瞳孔检测算法
（最早版本，无任何优化，无光斑剔除，无先验信息）
"""

import cv2
import numpy as np
import time

def detect_pupil_ellipse(image, visualize=False):
    start_time = time.time()
    vis_img = None

    # 1. 灰度化
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2. 直方图均衡化
    gray = cv2.equalizeHist(gray)

    # 3. 高斯滤波
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. 自适应阈值二值化
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # 5. 闭运算填充小孔
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 6. 找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return (None, None), False, (time.time() - start_time) * 1000, None

    # 7. 取面积最大的轮廓
    largest_contour = max(contours, key=cv2.contourArea)

    if len(largest_contour) < 5:
        return (None, None), False, (time.time() - start_time) * 1000, None

    # 8. 椭圆拟合
    ellipse = cv2.fitEllipse(largest_contour)
    center = (int(ellipse[0][0]), int(ellipse[0][1]))

    elapsed_time = (time.time() - start_time) * 1000

    if visualize:
        vis_img = image.copy()
        cv2.ellipse(vis_img, ellipse, (0, 255, 0), 2)
        cv2.circle(vis_img, center, 3, (0, 0, 255), -1)

    return center, True, elapsed_time, vis_img