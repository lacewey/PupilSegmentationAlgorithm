"""
YOLOv11 数据准备脚本
功能：
1. 检查数据重叠（确保训练集和测试集不重叠）
2. 划分训练/验证集（从非测试集中按80/20划分，保持条件平衡）
3. 转换JSON标注为YOLO格式
4. 复制图像到YOLO目录
"""

import os
import json
import shutil
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =========================================================
# 配置路径
# =========================================================
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"

# 原始数据
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data/raw/eyetracking_datasets")
ANALYSIS_DATA = os.path.join(PROJECT_ROOT, "data/analysis/updatedata/cockpit_feature_analysis_labeled.csv")
TEST_SET_CSV = os.path.join(PROJECT_ROOT, "data/processed/test_set.csv")

# YOLO目录
YOLO_DIR = os.path.join(PROJECT_ROOT, "data/yolo")
YOLO_IMAGES_DIR = os.path.join(YOLO_DIR, "images")
YOLO_LABELS_DIR = os.path.join(YOLO_DIR, "labels")

# 子目录
TRAIN_IMAGES = os.path.join(YOLO_IMAGES_DIR, "train")
VAL_IMAGES = os.path.join(YOLO_IMAGES_DIR, "val")
TEST_IMAGES = os.path.join(YOLO_IMAGES_DIR, "test")
TRAIN_LABELS = os.path.join(YOLO_LABELS_DIR, "train")
VAL_LABELS = os.path.join(YOLO_LABELS_DIR, "val")
TEST_LABELS = os.path.join(YOLO_LABELS_DIR, "test")

# =========================================================
# 创建目录
# =========================================================
os.makedirs(TRAIN_IMAGES, exist_ok=True)
os.makedirs(VAL_IMAGES, exist_ok=True)
os.makedirs(TEST_IMAGES, exist_ok=True)
os.makedirs(TRAIN_LABELS, exist_ok=True)
os.makedirs(VAL_LABELS, exist_ok=True)
os.makedirs(TEST_LABELS, exist_ok=True)

print("=" * 60)
print("YOLOv11 数据准备")
print("=" * 60)

# =========================================================
# 1. 加载数据
# =========================================================
print("\n[1/5] 加载数据...")

# 清洗后的全部数据（4,937张）
full_df = pd.read_csv(ANALYSIS_DATA)
print(f"  清洗后总图像数: {len(full_df)}")

# 测试集（2,100张）
test_df = pd.read_csv(TEST_SET_CSV)
print(f"  测试集图像数: {len(test_df)}")

# 检查测试集是否都是清洗后数据的子集
test_ids = set(test_df['image_id'].values)
full_ids = set(full_df['image_id'].values)
is_subset = test_ids.issubset(full_ids)
print(f"  测试集是否是全集的子集: {is_subset}")

if not is_subset:
    print("  ⚠️ 警告: 测试集包含不在清洗后数据中的图像")
    # 找出不在清洗后数据中的测试图像
    orphan = test_ids - full_ids
    print(f"  孤儿图像: {orphan}")

# =========================================================
# 2. 划分训练/验证集
# =========================================================
print("\n[2/5] 划分训练/验证集...")

# 训练池 = 全部数据 - 测试集
train_pool = full_df[~full_df['image_id'].isin(test_ids)].copy()
print(f"  训练池图像数: {len(train_pool)}")

# 按条件分层采样，80%训练，20%验证
train_ids, val_ids = train_test_split(
    train_pool['image_id'].values,
    test_size=0.2,
    random_state=42,
    stratify=train_pool['condition']
)

print(f"  训练集: {len(train_ids)} 张")
print(f"  验证集: {len(val_ids)} 张")
print(f"  测试集: {len(test_ids)} 张")

# 保存ID列表
os.makedirs(os.path.join(YOLO_DIR, "splits"), exist_ok=True)
pd.Series(train_ids).to_csv(os.path.join(YOLO_DIR, "splits", "train_ids.txt"), index=False, header=False)
pd.Series(val_ids).to_csv(os.path.join(YOLO_DIR, "splits", "val_ids.txt"), index=False, header=False)
pd.Series(list(test_ids)).to_csv(os.path.join(YOLO_DIR, "splits", "test_ids.txt"), index=False, header=False)
print(f"  已保存ID列表到: {YOLO_DIR}/splits/")

# =========================================================
# 3. 转换标注格式
# =========================================================
print("\n[3/5] 转换标注格式...")


def get_image_path(image_id):
    """根据image_id获取图像路径"""
    subject = image_id.split('_')[0]
    return os.path.join(RAW_DATA_DIR, subject, "images", f"{image_id}.jpg")


def get_json_path(image_id):
    """根据image_id获取JSON标注路径"""
    subject = image_id.split('_')[0]
    return os.path.join(RAW_DATA_DIR, subject, "labels", f"{image_id}.json")


def convert_bbox_to_yolo(bbox, img_w, img_h):
    """
    将绝对坐标的bbox转换为YOLO格式
    bbox: (x1, y1, x2, y2) 边界框左上角和右下角坐标
    返回: (center_x, center_y, width, height) 归一化到0-1
    """
    x1, y1, x2, y2 = bbox
    # 确保坐标正确（x1<x2, y1<y2）
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    # 中心点坐标
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    # 宽高
    w = x2 - x1
    h = y2 - y1

    # 归一化
    return cx / img_w, cy / img_h, w / img_w, h / img_h


def process_ids_to_yolo(image_ids, target_images_dir, target_labels_dir):
    """处理一批图像ID，转换为YOLO格式"""
    success_count = 0
    fail_count = 0

    for image_id in tqdm(image_ids, desc=f"  转换 {len(image_ids)} 张"):
        img_path = get_image_path(image_id)
        json_path = get_json_path(image_id)

        # 检查文件是否存在
        if not os.path.exists(img_path):
            print(f"    ⚠️ 图像不存在: {img_path}")
            fail_count += 1
            continue
        if not os.path.exists(json_path):
            print(f"    ⚠️ 标注不存在: {json_path}")
            fail_count += 1
            continue

        # 读取图像尺寸
        import cv2
        img = cv2.imread(img_path)
        if img is None:
            print(f"    ⚠️ 无法读取图像: {img_path}")
            fail_count += 1
            continue
        h, w = img.shape[:2]

        # 读取JSON标注
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 查找 pupil_contour
        found = False
        for shape in data.get('shapes', []):
            if shape['label'] == 'pupil_contour':
                points = shape['points']
                if len(points) >= 2:
                    x1, y1 = points[0]
                    x2, y2 = points[1]
                    bbox = (x1, y1, x2, y2)
                    yolo_bbox = convert_bbox_to_yolo(bbox, w, h)

                    # 写入txt文件
                    txt_path = os.path.join(target_labels_dir, f"{image_id}.txt")
                    with open(txt_path, 'w') as f_out:
                        f_out.write(f"0 {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n")

                    # 复制图像到目标目录
                    dst_img_path = os.path.join(target_images_dir, f"{image_id}.jpg")
                    shutil.copy2(img_path, dst_img_path)

                    found = True
                    success_count += 1
                    break

        if not found:
            print(f"    ⚠️ 未找到pupil_contour: {image_id}")
            fail_count += 1

    return success_count, fail_count


# 处理训练集
print("\n  处理训练集...")
train_success, train_fail = process_ids_to_yolo(
    train_ids, TRAIN_IMAGES, TRAIN_LABELS
)

# 处理验证集
print("\n  处理验证集...")
val_success, val_fail = process_ids_to_yolo(
    val_ids, VAL_IMAGES, VAL_LABELS
)

# 处理测试集
print("\n  处理测试集...")
test_success, test_fail = process_ids_to_yolo(
    list(test_ids), TEST_IMAGES, TEST_LABELS
)

print(f"\n  转换完成:")
print(f"    训练集: 成功 {train_success}, 失败 {train_fail}")
print(f"    验证集: 成功 {val_success}, 失败 {val_fail}")
print(f"    测试集: 成功 {test_success}, 失败 {test_fail}")

# =========================================================
# 4. 创建数据集配置文件
# =========================================================
print("\n[4/5] 创建数据集配置文件...")

# 修复：先处理路径，避免 f-string 中的反斜杠
yolo_dir_forward = YOLO_DIR.replace('\\', '/')

dataset_yaml = f"""
# YOLOv11 数据集配置
path: {yolo_dir_forward}
train: images/train
val: images/val
test: images/test

nc: 1
names: ['pupil']
"""

yaml_path = os.path.join(YOLO_DIR, "dataset.yaml")
with open(yaml_path, 'w', encoding='utf-8') as f:
    f.write(dataset_yaml.strip())
print(f"  已保存: {yaml_path}")

# =========================================================
# 5. 生成数据统计报告
# =========================================================
print("\n[5/5] 生成数据统计报告...")

report = f"""
========================================
YOLOv11 数据准备报告
========================================

【数据来源】
  原始图像: {RAW_DATA_DIR}
  清洗后总数: {len(full_df)} 张
  测试集: {len(test_ids)} 张（来自 test_set.csv）

【数据划分】
  训练集: {len(train_ids)} 张
  验证集: {len(val_ids)} 张
  测试集: {len(test_ids)} 张

【YOLO数据位置】
  图像目录: {YOLO_IMAGES_DIR}
  标签目录: {YOLO_LABELS_DIR}

【类别】
  class_id: 0
  类别名: pupil

【配置文件】
  {yaml_path}

【转换结果】
  训练集: {train_success}/{len(train_ids)} 成功
  验证集: {val_success}/{len(val_ids)} 成功
  测试集: {test_success}/{len(test_ids)} 成功

========================================
"""

report_path = os.path.join(YOLO_DIR, "data_preparation_report.txt")
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)
print(report)

print("\n✅ YOLOv11 数据准备完成！")
print(f"\n下一步: 训练YOLOv11模型")
print(f"   cd {PROJECT_ROOT}")
print(f"   python src/deeplearning/train_yolo.py")