"""
探查新数据集结构
路径: D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/raw/eyetracking_datasets/
"""

import os
import numpy as np
import cv2

# 数据集根目录
DATA_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/raw/eyetracking_datasets"

# 列出所有被试
subjects = [d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))]
print(f"发现 {len(subjects)} 个被试文件夹: {subjects}")

# 统计每个被试的图像数量
total_images = 0
for subject in subjects:
    images_dir = os.path.join(DATA_ROOT, subject, "images")
    if os.path.exists(images_dir):
        img_count = len([f for f in os.listdir(images_dir) if f.endswith('.png') or f.endswith('.jpg')])
        print(f"{subject}: {img_count} 张图像")
        total_images += img_count
    else:
        print(f"{subject}: images文件夹不存在")

print(f"\n总图像数: {total_images}")

# 读取一个样本，查看尺寸和标注格式
sample_subject = subjects[0]
sample_images_dir = os.path.join(DATA_ROOT, sample_subject, "images")
sample_labels_dir = os.path.join(DATA_ROOT, sample_subject, "labels")

if os.path.exists(sample_images_dir):
    sample_img_file = os.listdir(sample_images_dir)[0]
    sample_img_path = os.path.join(sample_images_dir, sample_img_file)
    sample_img = cv2.imread(sample_img_path)
    print(f"\n样本图像: {sample_img_file}")
    print(f"图像形状: {sample_img.shape}")

# 查看标注格式
if os.path.exists(sample_labels_dir):
    sample_label_file = os.listdir(sample_labels_dir)[0]
    sample_label_path = os.path.join(sample_labels_dir, sample_label_file)

    # 判断标注文件格式
    if sample_label_file.endswith('.npy'):
        label = np.load(sample_label_path)
        print(f"标注形状: {label.shape}")
        print(f"标注取值: {np.unique(label)}")
    elif sample_label_file.endswith('.png') or sample_label_file.endswith('.jpg'):
        label = cv2.imread(sample_label_path, cv2.IMREAD_GRAYSCALE)
        print(f"标注形状: {label.shape}")
        print(f"标注取值: {np.unique(label)}")