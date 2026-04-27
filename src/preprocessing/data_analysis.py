"""
机舱环境数据集特征分析（JSON标注版）
对S01-S05所有图像进行全量分析，生成可溯源的可视化图表
"""

import os
import json
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# =========================================================
# 配置路径
# =========================================================
DATA_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/raw/eyetracking_datasets"
OUTPUT_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_json_annotation(json_path):
    """
    解析JSON标注文件，提取瞳孔中心、瞳孔区域、眼部区域

    返回:
        pupil_center: (x, y) 瞳孔中心坐标
        pupil_bbox: (x1, y1, x2, y2) 瞳孔边界框
        eye_bbox: (x1, y1, x2, y2) 眼部边界框
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    pupil_center = None
    pupil_bbox = None
    eye_bbox = None

    for shape in data.get('shapes', []):
        label = shape['label']
        points = shape['points']

        if label == 'pupil_center':
            # 瞳孔中心：单个点
            pupil_center = (points[0][0], points[0][1])

        elif label == 'pupil_contour':
            # 瞳孔轮廓：矩形框的两个对角点
            if len(points) >= 2:
                x1, y1 = points[0]
                x2, y2 = points[1]
                pupil_bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

        elif label == 'eye_region':
            # 眼部区域：矩形框的两个对角点
            if len(points) >= 2:
                x1, y1 = points[0]
                x2, y2 = points[1]
                eye_bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    return pupil_center, pupil_bbox, eye_bbox

def extract_features_from_bbox(pupil_bbox, eye_bbox=None):
    """
    从边界框提取特征（无需图像）

    参数:
        pupil_bbox: (x1, y1, x2, y2) 瞳孔边界框
        eye_bbox: (x1, y1, x2, y2) 眼部边界框（可选）

    返回:
        瞳孔宽度、高度、面积、宽高比、离心率近似值
    """
    if pupil_bbox is None:
        return {
            'pupil_width': 0,
            'pupil_height': 0,
            'pupil_area': 0,
            'pupil_aspect_ratio': 0,
            'eccentricity': 0,
            'eye_width': 0,
            'eye_height': 0
        }

    x1, y1, x2, y2 = pupil_bbox
    width = x2 - x1
    height = y2 - y1
    area = width * height

    # 宽高比（越接近1越圆）
    aspect_ratio = width / height if height > 0 else 0

    # 离心率近似（基于椭圆假设：短轴/长轴）
    major = max(width, height)
    minor = min(width, height)
    if major > 0:
        eccentricity = np.sqrt(1 - (minor / major) ** 2)
    else:
        eccentricity = 0

    features = {
        'pupil_width': width,
        'pupil_height': height,
        'pupil_area': area,
        'pupil_aspect_ratio': aspect_ratio,
        'eccentricity': eccentricity
    }

    if eye_bbox:
        ex1, ey1, ex2, ey2 = eye_bbox
        features['eye_width'] = ex2 - ex1
        features['eye_height'] = ey2 - ey1

    return features

def analyze_all_subjects():
    """分析所有被试的数据"""

    subjects = ['S01', 'S02', 'S03', 'S04', 'S05']
    all_records = []

    for subject in subjects:
        images_dir = os.path.join(DATA_ROOT, subject, "images")
        labels_dir = os.path.join(DATA_ROOT, subject, "labels")

        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"跳过 {subject}: 文件夹不存在")
            continue

        # 获取JSON文件
        json_files = [f for f in os.listdir(labels_dir) if f.endswith('.json')]
        print(f"处理 {subject}: {len(json_files)} 个标注文件")

        for json_file in tqdm(json_files, desc=f"{subject}"):
            img_id = json_file.replace('.json', '')
            json_path = os.path.join(labels_dir, json_file)

            # 对应的图像路径
            img_path = os.path.join(images_dir, f"{img_id}.jpg")
            if not os.path.exists(img_path):
                img_path = os.path.join(images_dir, f"{img_id}.png")
                if not os.path.exists(img_path):
                    continue

            try:
                # 解析JSON
                pupil_center, pupil_bbox, eye_bbox = parse_json_annotation(json_path)

                if pupil_center is None:
                    continue

                # 提取特征
                features = extract_features_from_bbox(pupil_bbox, eye_bbox)

                # 读取图像计算亮度（可选）
                image = cv2.imread(img_path)
                if image is not None:
                    if len(image.shape) == 3:
                        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    else:
                        gray = image
                    brightness = np.mean(gray)
                    bright_ratio = np.sum(gray > 250) / gray.size
                else:
                    brightness = 0
                    bright_ratio = 0

                all_records.append({
                    'subject': subject,
                    'image_id': img_id,
                    'image_path': img_path,
                    'pupil_center_x': pupil_center[0],
                    'pupil_center_y': pupil_center[1],
                    'pupil_width': features['pupil_width'],
                    'pupil_height': features['pupil_height'],
                    'pupil_area': features['pupil_area'],
                    'pupil_aspect_ratio': features['pupil_aspect_ratio'],
                    'eccentricity': features['eccentricity'],
                    'brightness': brightness,
                    'bright_ratio': bright_ratio
                })

            except Exception as e:
                print(f"  错误: {json_file} - {e}")
                continue

    df = pd.DataFrame(all_records)
    df.to_csv(os.path.join(OUTPUT_DIR, "cockpit_feature_analysis.csv"), index=False)
    print(f"\n✅ 特征数据已保存: {OUTPUT_DIR}/cockpit_feature_analysis.csv")
    print(f"总有效样本: {len(df)} 张")

    return df

def plot_distributions(df):
    """绘制分布图"""

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1. 瞳孔面积分布
    ax1 = axes[0, 0]
    ax1.hist(df['pupil_area'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(df['pupil_area'].mean(), color='red', linestyle='--',
                label=f'均值: {df["pupil_area"].mean():.0f}')
    ax1.axvline(df['pupil_area'].quantile(0.25), color='orange', linestyle=':',
                label=f'25%: {df["pupil_area"].quantile(0.25):.0f}')
    ax1.axvline(df['pupil_area'].quantile(0.75), color='orange', linestyle=':',
                label=f'75%: {df["pupil_area"].quantile(0.75):.0f}')
    ax1.set_xlabel('瞳孔面积（像素）')
    ax1.set_ylabel('频次')
    ax1.set_title(f'瞳孔面积分布 (n={len(df)})')
    ax1.legend()

    # 2. 瞳孔宽高比分布
    ax2 = axes[0, 1]
    ax2.hist(df['pupil_aspect_ratio'], bins=50, edgecolor='black', alpha=0.7, color='forestgreen')
    ax2.axvline(df['pupil_aspect_ratio'].mean(), color='red', linestyle='--',
                label=f'均值: {df["pupil_aspect_ratio"].mean():.3f}')
    ax2.set_xlabel('宽高比（1=正圆）')
    ax2.set_ylabel('频次')
    ax2.set_title('瞳孔宽高比分布')
    ax2.legend()

    # 3. 离心率分布
    ax3 = axes[0, 2]
    ax3.hist(df['eccentricity'], bins=50, edgecolor='black', alpha=0.7, color='purple')
    ax3.axvline(df['eccentricity'].mean(), color='red', linestyle='--',
                label=f'均值: {df["eccentricity"].mean():.3f}')
    ax3.axvline(df['eccentricity'].quantile(0.75), color='orange', linestyle=':',
                label=f'75%: {df["eccentricity"].quantile(0.75):.3f}')
    ax3.axvline(df['eccentricity'].quantile(0.9), color='brown', linestyle=':',
                label=f'90%: {df["eccentricity"].quantile(0.9):.3f}')
    ax3.set_xlabel('离心率（0=正圆, 1=极扁）')
    ax3.set_ylabel('频次')
    ax3.set_title('离心率分布（头部姿态）')
    ax3.legend()

    # 4. 亮度分布
    ax4 = axes[1, 0]
    ax4.hist(df['brightness'], bins=50, edgecolor='black', alpha=0.7, color='coral')
    ax4.axvline(df['brightness'].mean(), color='red', linestyle='--',
                label=f'均值: {df["brightness"].mean():.1f}')
    ax4.axvline(df['brightness'].quantile(0.25), color='orange', linestyle=':',
                label=f'25%: {df["brightness"].quantile(0.25):.1f}')
    ax4.axvline(df['brightness'].quantile(0.75), color='orange', linestyle=':',
                label=f'75%: {df["brightness"].quantile(0.75):.1f}')
    ax4.set_xlabel('亮度值')
    ax4.set_ylabel('频次')
    ax4.set_title('亮度分布')
    ax4.legend()

    # 5. 高亮比例分布
    ax5 = axes[1, 1]
    ax5.hist(df['bright_ratio'] * 100, bins=50, edgecolor='black', alpha=0.7, color='goldenrod')
    ax5.axvline(df['bright_ratio'].mean() * 100, color='red', linestyle='--',
                label=f'均值: {df["bright_ratio"].mean()*100:.2f}%')
    ax5.axvline(df['bright_ratio'].quantile(0.9) * 100, color='orange', linestyle=':',
                label=f'90%: {df["bright_ratio"].quantile(0.9)*100:.2f}%')
    ax5.set_xlabel('高亮像素比例（%）')
    ax5.set_ylabel('频次')
    ax5.set_title('镜面反射分布')
    ax5.legend()

    # 6. 瞳孔面积 vs 离心率散点图
    ax6 = axes[1, 2]
    ax6.scatter(df['pupil_area'], df['eccentricity'], alpha=0.3, s=5, c='blue')
    ax6.set_xlabel('瞳孔面积（像素）')
    ax6.set_ylabel('离心率')
    ax6.set_title('瞳孔面积 vs 离心率')
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cockpit_distributions.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ 分布图已保存: {OUTPUT_DIR}/cockpit_distributions.png")

def plot_boxplots(df):
    """绘制箱线图"""

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))

    # 瞳孔面积
    axes[0].boxplot(df['pupil_area'], vert=True)
    axes[0].set_ylabel('瞳孔面积（像素）')
    axes[0].set_title('瞳孔面积箱线图')
    axes[0].grid(True, linestyle='--', alpha=0.7)

    # 宽高比
    axes[1].boxplot(df['pupil_aspect_ratio'], vert=True)
    axes[1].set_ylabel('宽高比')
    axes[1].set_title('瞳孔宽高比箱线图')
    axes[1].grid(True, linestyle='--', alpha=0.7)

    # 离心率
    axes[2].boxplot(df['eccentricity'], vert=True)
    axes[2].set_ylabel('离心率')
    axes[2].set_title('离心率箱线图')
    axes[2].grid(True, linestyle='--', alpha=0.7)

    # 亮度
    axes[3].boxplot(df['brightness'], vert=True)
    axes[3].set_ylabel('亮度值')
    axes[3].set_title('亮度箱线图')
    axes[3].grid(True, linestyle='--', alpha=0.7)

    # 高亮比例
    axes[4].boxplot(df['bright_ratio'] * 100, vert=True)
    axes[4].set_ylabel('高亮像素比例（%）')
    axes[4].set_title('镜面反射箱线图')
    axes[4].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cockpit_boxplots.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ 箱线图已保存: {OUTPUT_DIR}/cockpit_boxplots.png")

def find_outliers(df):
    """找出异常值"""

    outliers = []

    conditions = [
        ('pupil_area_zero', df['pupil_area'] == 0, '瞳孔面积为0'),
        ('pupil_area_small', (df['pupil_area'] > 0) & (df['pupil_area'] < 100), '瞳孔面积过小(<100)'),
        ('eccentricity_high', df['eccentricity'] > 0.8, '离心率过高(>0.8)'),
        ('bright_ratio_high', df['bright_ratio'] > 0.05, '高亮比例过高(>5%)'),
        ('aspect_ratio_extreme', (df['pupil_aspect_ratio'] > 2) | (df['pupil_aspect_ratio'] < 0.5), '宽高比极端'),
    ]

    for name, mask, desc in conditions:
        outlier_df = df[mask].copy()
        if len(outlier_df) > 0:
            outlier_df['outlier_type'] = desc
            outliers.append(outlier_df)
            print(f"{desc}: {len(outlier_df)} 张")

    if outliers:
        all_outliers = pd.concat(outliers, ignore_index=True)
        all_outliers.to_csv(os.path.join(OUTPUT_DIR, 'cockpit_outliers.csv'), index=False)
        print(f"\n✅ 异常值已保存: {OUTPUT_DIR}/cockpit_outliers.csv")
    else:
        print("未发现异常值")

def plot_by_subject(df):
    """按被试分组绘制箱线图"""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    subjects = ['S01', 'S02', 'S03', 'S04', 'S05']
    subject_data = {s: df[df['subject'] == s] for s in subjects}

    # 瞳孔面积按被试分布
    ax1 = axes[0]
    data = [subject_data[s]['pupil_area'].dropna() for s in subjects]
    bp1 = ax1.boxplot(data, labels=subjects)
    ax1.set_ylabel('瞳孔面积（像素）')
    ax1.set_title('各被试瞳孔面积分布')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 离心率按被试分布
    ax2 = axes[1]
    data2 = [subject_data[s]['eccentricity'].dropna() for s in subjects]
    bp2 = ax2.boxplot(data2, labels=subjects)
    ax2.set_ylabel('离心率')
    ax2.set_title('各被试离心率分布')
    ax2.grid(True, linestyle='--', alpha=0.7)

    # 亮度按被试分布
    ax3 = axes[2]
    data3 = [subject_data[s]['brightness'].dropna() for s in subjects]
    bp3 = ax3.boxplot(data3, labels=subjects)
    ax3.set_ylabel('亮度值')
    ax3.set_title('各被试亮度分布')
    ax3.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cockpit_by_subject.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ 被试分组图已保存: {OUTPUT_DIR}/cockpit_by_subject.png")

def generate_summary_report(df):
    """生成统计摘要报告"""

    report = f"""
========================================
机舱环境数据集特征分析报告
========================================
分析样本数: {len(df)} 张
被试: S01, S02, S03, S04, S05

【瞳孔面积分布】
  最小值: {df['pupil_area'].min():.0f}
  最大值: {df['pupil_area'].max():.0f}
  均值: {df['pupil_area'].mean():.1f}
  标准差: {df['pupil_area'].std():.1f}
  25%分位: {df['pupil_area'].quantile(0.25):.0f}
  50%分位: {df['pupil_area'].quantile(0.5):.0f}
  75%分位: {df['pupil_area'].quantile(0.75):.0f}

【瞳孔宽高比分布】
  最小值: {df['pupil_aspect_ratio'].min():.3f}
  最大值: {df['pupil_aspect_ratio'].max():.3f}
  均值: {df['pupil_aspect_ratio'].mean():.3f}
  标准差: {df['pupil_aspect_ratio'].std():.3f}

【离心率分布（头部姿态）】
  最小值: {df['eccentricity'].min():.4f}
  最大值: {df['eccentricity'].max():.4f}
  均值: {df['eccentricity'].mean():.4f}
  标准差: {df['eccentricity'].std():.4f}
  75%分位: {df['eccentricity'].quantile(0.75):.4f}
  90%分位: {df['eccentricity'].quantile(0.9):.4f}
  95%分位: {df['eccentricity'].quantile(0.95):.4f}

【亮度分布】
  最小值: {df['brightness'].min():.1f}
  最大值: {df['brightness'].max():.1f}
  均值: {df['brightness'].mean():.1f}
  标准差: {df['brightness'].std():.1f}
  25%分位: {df['brightness'].quantile(0.25):.1f}
  50%分位: {df['brightness'].quantile(0.5):.1f}
  75%分位: {df['brightness'].quantile(0.75):.1f}

【高亮比例分布（镜面反射）】
  最小值: {df['bright_ratio'].min():.6f}
  最大值: {df['bright_ratio'].max():.6f}
  均值: {df['bright_ratio'].mean():.6f}
  标准差: {df['bright_ratio'].std():.6f}
  90%分位: {df['bright_ratio'].quantile(0.9):.6f}
  95%分位: {df['bright_ratio'].quantile(0.95):.6f}

【各被试样本数】
  S01: {(df['subject'] == 'S01').sum()} 张
  S02: {(df['subject'] == 'S02').sum()} 张
  S03: {(df['subject'] == 'S03').sum()} 张
  S04: {(df['subject'] == 'S04').sum()} 张
  S05: {(df['subject'] == 'S05').sum()} 张

【异常值统计】
  瞳孔面积为0: {(df['pupil_area'] == 0).sum()} 张
  瞳孔面积<100: {((df['pupil_area'] > 0) & (df['pupil_area'] < 100)).sum()} 张
  离心率>0.8: {(df['eccentricity'] > 0.8).sum()} 张
  高亮比例>5%: {(df['bright_ratio'] > 0.05).sum()} 张
========================================
"""
    with open(os.path.join(OUTPUT_DIR, 'cockpit_analysis_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    print(report)
    print(f"✅ 分析报告已保存: {OUTPUT_DIR}/cockpit_analysis_report.txt")

# =========================================================
# 主程序
# =========================================================
if __name__ == "__main__":
    print("=" * 50)
    print("开始分析机舱环境数据集（JSON标注版）")
    print("=" * 50)

    # 1. 提取特征
    df = analyze_all_subjects()

    if len(df) == 0:
        print("未找到有效数据，请检查路径和标注格式")
        exit()

    # 2. 绘制分布图
    plot_distributions(df)

    # 3. 绘制箱线图
    plot_boxplots(df)

    # 4. 按被试分组
    plot_by_subject(df)

    # 5. 找出异常值
    find_outliers(df)

    # 6. 生成摘要报告
    generate_summary_report(df)

    print("\n" + "=" * 50)
    print("分析完成！")
    print(f"所有结果已保存至: {OUTPUT_DIR}")
    print("=" * 50)