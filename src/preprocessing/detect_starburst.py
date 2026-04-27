# src/preprocessing/detect_starburst.py (优化版)
import cv2
import numpy as np
import time
import json
import os


def load_pupil_bbox(json_path):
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


def get_initial_center_from_bbox(bbox):
    if bbox:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    return None


def find_edge_on_ray(gray, cx, cy, angle, max_radius=60, step=5):
    points = []
    intensities = []
    for r in range(step, max_radius, step):
        x = int(cx + r * np.cos(angle))
        y = int(cy + r * np.sin(angle))
        if x < 0 or x >= gray.shape[1] or y < 0 or y >= gray.shape[0]:
            break
        points.append((x, y))
        # 局部均值（平滑）
        x1 = max(0, x - 2)
        x2 = min(gray.shape[1], x + 2)
        y1 = max(0, y - 2)
        y2 = min(gray.shape[0], y + 2)
        intensities.append(np.mean(gray[y1:y2, x1:x2]))
    if len(intensities) < 5:
        return None
    # 梯度
    gradients = np.diff(intensities)
    if len(gradients) == 0:
        return None
    max_grad_idx = np.argmax(gradients)
    edge_idx = max_grad_idx + 1
    if edge_idx < len(points):
        return points[edge_idx]
    return None


def fit_ellipse_ransac(points, max_trials=50, min_samples=5, inlier_threshold=8.0):
    if len(points) < 5:
        return None, None
    points = np.array(points, dtype=np.float32)
    n = len(points)
    best_ellipse = None
    best_inlier_count = 0
    for _ in range(max_trials):
        indices = np.random.choice(n, min_samples, replace=False)
        sample = points[indices]
        try:
            ellipse = cv2.fitEllipse(sample.reshape(-1, 1, 2))
            (cx, cy), (a, b), angle = ellipse
            if a < 1e-3 or b < 1e-3:
                continue
            # 计算点到椭圆边界距离
            inliers = []
            for p in points:
                dx = p[0] - cx
                dy = p[1] - cy
                rad = np.radians(angle)
                cos_a = np.cos(rad)
                sin_a = np.sin(rad)
                x_rot = dx * cos_a + dy * sin_a
                y_rot = -dx * sin_a + dy * cos_a
                val = (x_rot ** 2 / (a / 2) ** 2) + (y_rot ** 2 / (b / 2) ** 2)
                if val < inlier_threshold:
                    inliers.append(p)
            if len(inliers) > best_inlier_count:
                best_inlier_count = len(inliers)
                best_ellipse = ellipse
        except:
            continue
    if best_ellipse is None:
        return None, None
    # 重新用所有内点拟合最终椭圆
    # 简化：直接返回best_ellipse，不重新拟合
    return best_ellipse, None


def detect_pupil_starburst(image, json_path=None, visualize=False):
    start_time = time.time()
    vis_img = None
    bbox = load_pupil_bbox(json_path) if json_path else None
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    center = get_initial_center_from_bbox(bbox)
    if center is None:
        h, w = gray.shape
        center = (w // 2, h // 2)
    cx, cy = center

    num_rays = 12  # 减少射线
    max_radius = 60  # 减小搜索半径
    all_edge_points = []

    for iteration in range(2):  # 迭代2次
        ray_points = []
        for i in range(num_rays):
            angle = 2 * np.pi * i / num_rays
            edge = find_edge_on_ray(gray_blur, cx, cy, angle, max_radius, step=5)
            if edge is not None:
                # 可选：过滤掉不在 bbox 内的点
                if bbox:
                    x1, y1, x2, y2 = bbox
                    if x1 <= edge[0] <= x2 and y1 <= edge[1] <= y2:
                        ray_points.append(edge)
                else:
                    ray_points.append(edge)
        if len(ray_points) < 5:
            break
        ellipse, _ = fit_ellipse_ransac(ray_points, max_trials=50, inlier_threshold=8.0)
        if ellipse is not None:
            (cx_new, cy_new), (a, b), angle = ellipse
            cx, cy = int(cx_new), int(cy_new)
            all_edge_points.extend(ray_points)
        else:
            all_edge_points.extend(ray_points)

    # 最终拟合
    final_ellipse, _ = fit_ellipse_ransac(all_edge_points, max_trials=50, inlier_threshold=8.0)
    if final_ellipse is None:
        return (None, None), False, (time.time() - start_time) * 1000, None
    ((cx, cy), (a, b), angle) = final_ellipse
    final_center = (int(cx), int(cy))
    elapsed = (time.time() - start_time) * 1000

    if visualize:
        vis_img = image.copy()
        cv2.ellipse(vis_img, final_ellipse, (0, 255, 0), 2)
        cv2.circle(vis_img, final_center, 3, (0, 0, 255), -1)
        for pt in all_edge_points:
            cv2.circle(vis_img, pt, 1, (255, 0, 0), -1)
        if bbox:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return final_center, True, elapsed, vis_img


if __name__ == "__main__":
    import pandas as pd

    OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
    test_set = pd.read_csv(os.path.join(OUTPUT_DIR, "test_set.csv"))
    row = test_set.iloc[0]
    img = cv2.imread(row['image_path'])
    json_path = row['image_path'].replace('images', 'labels').replace('.jpg', '.json')
    center, success, t, vis = detect_pupil_starburst(img, json_path, visualize=True)
    print(f"Center: {center}, success: {success}, time: {t:.2f}ms")
    if vis is not None:
        cv2.imshow("Starburst", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()