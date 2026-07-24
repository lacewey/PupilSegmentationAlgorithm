"""
算法性能对比可视化脚本
生成三个图：
1. 误差箱线图（传统算法） - 对比三种传统算法在不同头部姿态下的误差分布
2. 误差箱线图（含YOLOv11） - 对比四种算法在不同头部姿态下的误差分布
3. 运行耗时对比柱状图 - 对比四种算法的平均处理时间
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目路径
PROJECT_ROOT = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm"
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results/figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_algorithm_results():
    """加载各算法的检测结果"""
    results = {}

    # 椭圆拟合结果
    ellipse_path = os.path.join(RESULTS_DIR, "ellipse_results.csv")
    if os.path.exists(ellipse_path):
        df = pd.read_csv(ellipse_path)
        df_success = df[df['success'] == True]
        results['椭圆拟合'] = {
            'normal': df_success[df_success['condition'] == 'normal']['error_px'].dropna().values,
            'transition': df_success[df_success['condition'] == 'transition']['error_px'].dropna().values,
            'head_pose': df_success[df_success['condition'] == 'head_pose']['error_px'].dropna().values,
            'time_ms': 5.39
        }
        print(f"椭圆拟合: normal={len(results['椭圆拟合']['normal'])}, "
              f"transition={len(results['椭圆拟合']['transition'])}, "
              f"head_pose={len(results['椭圆拟合']['head_pose'])}")

    # 阈值分割结果
    threshold_path = os.path.join(RESULTS_DIR, "threshold_results.csv")
    if os.path.exists(threshold_path):
        df = pd.read_csv(threshold_path)
        df_success = df[df['success'] == True]
        results['阈值分割'] = {
            'normal': df_success[df_success['condition'] == 'normal']['error_px'].dropna().values,
            'transition': df_success[df_success['condition'] == 'transition']['error_px'].dropna().values,
            'head_pose': df_success[df_success['condition'] == 'head_pose']['error_px'].dropna().values,
            'time_ms': 10.0
        }
        print(f"阈值分割: normal={len(results['阈值分割']['normal'])}, "
              f"transition={len(results['阈值分割']['transition'])}, "
              f"head_pose={len(results['阈值分割']['head_pose'])}")

    # 径向对称结果
    radial_path = os.path.join(RESULTS_DIR, "radial_results.csv")
    if os.path.exists(radial_path):
        df = pd.read_csv(radial_path)
        df_success = df[df['success'] == True]
        results['径向对称'] = {
            'normal': df_success[df_success['condition'] == 'normal']['error_px'].dropna().values,
            'transition': df_success[df_success['condition'] == 'transition']['error_px'].dropna().values,
            'head_pose': df_success[df_success['condition'] == 'head_pose']['error_px'].dropna().values,
            'time_ms': 167.0
        }
        print(f"径向对称: normal={len(results['径向对称']['normal'])}, "
              f"transition={len(results['径向对称']['transition'])}, "
              f"head_pose={len(results['径向对称']['head_pose'])}")

    # YOLOv11结果
    yolo_path = os.path.join(RESULTS_DIR, "yolo_results.csv")
    if os.path.exists(yolo_path):
        df = pd.read_csv(yolo_path)
        df_success = df[df['success'] == True]
        results['YOLOv11'] = {
            'normal': df_success[df_success['condition'] == 'normal']['error_px'].dropna().values,
            'transition': df_success[df_success['condition'] == 'transition']['error_px'].dropna().values,
            'head_pose': df_success[df_success['condition'] == 'head_pose']['error_px'].dropna().values,
            'time_ms': 15.0
        }
        print(f"YOLOv11: normal={len(results['YOLOv11']['normal'])}, "
              f"transition={len(results['YOLOv11']['transition'])}, "
              f"head_pose={len(results['YOLOv11']['head_pose'])}")

    return results


def plot_error_boxplot_traditional(results, save_path):
    """
    图1：误差箱线图（仅传统算法）
    横轴：三种传统算法（正常、过渡、头部姿态）
    纵轴：像素误差
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 6))

    conditions = ['normal', 'transition', 'head_pose']
    condition_names = ['正常条件', '过渡条件', '头部姿态']
    colors = ['#2ecc71', '#f39c12', '#e74c3c']

    for i, (cond, cond_name, color) in enumerate(zip(conditions, condition_names, colors)):
        ax = axes[i]

        data = []
        labels = []
        algo_names = ['椭圆拟合', '阈值分割', '径向对称']

        for algo in algo_names:
            if algo in results:
                errors = results[algo].get(cond, [])
                if len(errors) > 0:
                    q99 = np.percentile(errors, 99)
                    filtered_errors = errors[errors <= min(q99, 100)]
                    data.append(filtered_errors)
                    labels.append(algo)
                else:
                    data.append([])
                    labels.append(algo)

        bp = ax.boxplot(data, labels=labels, patch_artist=True,
                        showfliers=True, flierprops={'marker': '.', 'markersize': 2})

        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)

        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(1.5)

        ax.set_ylabel('像素误差 (px)', fontsize=12)
        ax.set_title(f'{cond_name}', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 60)
        ax.grid(True, alpha=0.3, axis='y')

        for j, algo in enumerate(algo_names):
            if algo in results and len(results[algo].get(cond, [])) > 0:
                median_val = np.median(results[algo][cond])
                ax.text(j + 1, 55, f'中位数: {median_val:.1f}px',
                        ha='center', fontsize=8, color='black')

    plt.suptitle('三种传统算法在不同头部姿态下的误差分布对比', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 传统算法误差箱线图已保存: {save_path}")


def plot_error_boxplot_with_yolo(results, save_path):
    """
    图2：误差箱线图（含YOLOv11）
    横轴：四种算法（正常、过渡、头部姿态）
    纵轴：像素误差
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    conditions = ['normal', 'transition', 'head_pose']
    condition_names = ['正常条件', '过渡条件', '头部姿态']
    algo_names = ['椭圆拟合', '阈值分割', '径向对称', 'YOLOv11']
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']

    for i, (cond, cond_name) in enumerate(zip(conditions, condition_names)):
        ax = axes[i]

        data = []
        labels = []
        box_colors = []

        for algo, color in zip(algo_names, colors):
            if algo in results:
                errors = results[algo].get(cond, [])
                if len(errors) > 0:
                    q99 = np.percentile(errors, 99)
                    filtered_errors = errors[errors <= min(q99, 80)]
                    data.append(filtered_errors)
                    labels.append(algo)
                    box_colors.append(color)
                    print(f"{cond_name} - {algo}: 中位数={np.median(filtered_errors):.1f}px, "
                          f"样本数={len(filtered_errors)}")
                else:
                    data.append([])
                    labels.append(algo)
                    box_colors.append(color)
            else:
                data.append([])
                labels.append(algo)
                box_colors.append(color)

        bp = ax.boxplot(data, labels=labels, patch_artist=True,
                        showfliers=True, flierprops={'marker': '.', 'markersize': 2, 'alpha': 0.5})

        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(1.5)

        ax.set_ylabel('像素误差 (px)', fontsize=12)
        ax.set_title(f'{cond_name}', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 60)
        ax.grid(True, alpha=0.3, axis='y')

        # 添加中位数标注
        for j, algo in enumerate(algo_names):
            if algo in results and len(results[algo].get(cond, [])) > 0:
                median_val = np.median(results[algo][cond])
                ax.text(j + 1, 52, f'{median_val:.1f}px',
                        ha='center', fontsize=9, color=box_colors[j], fontweight='bold')

    plt.suptitle('四种瞳孔检测算法在不同头部姿态下的误差分布对比', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 含YOLOv11误差箱线图已保存: {save_path}")


def plot_time_barplot(results, save_path):
    """
    图3：运行耗时对比柱状图
    横轴：四种算法
    纵轴：单张图片平均处理时间（毫秒）
    """
    algo_names = ['椭圆拟合', '阈值分割', '径向对称', 'YOLOv11']
    time_ms = []
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']

    for algo in algo_names:
        if algo in results:
            time_ms.append(results[algo]['time_ms'])
        else:
            time_ms.append(0)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(algo_names, time_ms, color=colors, edgecolor='black', linewidth=1.5)

    for bar, t in zip(bars, time_ms):
        if t > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    f'{t:.1f} ms', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.axhline(y=33, color='red', linestyle='--', linewidth=2, label='实时性阈值 (33ms, 30FPS)')
    ax.text(3, 18, '66 FPS', ha='center', fontsize=10, color='white',
            fontweight='bold', bbox=dict(facecolor='#9b59b6', alpha=0.8))

    ax.set_ylabel('平均处理时间 (ms)', fontsize=12)
    ax.set_xlabel('算法', fontsize=12)
    ax.set_title('四种瞳孔检测算法运行耗时对比', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 耗时对比柱状图已保存: {save_path}")


def plot_time_barplot_log(results, save_path):
    """
    图3备选：对数坐标柱状图（适合差异大的数据）
    """
    algo_names = ['椭圆拟合', '阈值分割', '径向对称', 'YOLOv11']
    time_ms = []
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']

    for algo in algo_names:
        if algo in results:
            time_ms.append(results[algo]['time_ms'])
        else:
            time_ms.append(0)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(algo_names, time_ms, color=colors, edgecolor='black', linewidth=1.5)

    for bar, t in zip(bars, time_ms):
        if t > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    f'{t:.1f} ms', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_yscale('log')
    ax.set_ylabel('平均处理时间 (ms) - 对数坐标', fontsize=12)
    ax.set_xlabel('算法', fontsize=12)
    ax.set_title('四种瞳孔检测算法运行耗时对比（对数坐标）', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.text(2, 120, '→ 实时性严重不足', ha='center', fontsize=10, color='red')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 耗时对比柱状图（对数坐标）已保存: {save_path}")


def main():
    print("=" * 60)
    print("生成算法性能对比图")
    print("=" * 60)

    results = load_algorithm_results()

    if not results:
        print("错误: 未找到任何算法结果文件")
        return

    # 图1：传统算法误差箱线图（3种算法）
    plot_error_boxplot_traditional(results, os.path.join(OUTPUT_DIR, "fig1_error_boxplot_traditional.png"))

    # 图2：含YOLOv11误差箱线图（4种算法）
    plot_error_boxplot_with_yolo(results, os.path.join(OUTPUT_DIR, "fig2_error_boxplot_with_yolo.png"))

    # 图3：耗时对比柱状图
    plot_time_barplot(results, os.path.join(OUTPUT_DIR, "fig3_time_barplot.png"))
    plot_time_barplot_log(results, os.path.join(OUTPUT_DIR, "fig3_time_barplot_log.png"))

    print("\n" + "=" * 60)
    print(f"所有图片已保存到: {OUTPUT_DIR}")
    print("  - fig1_error_boxplot_traditional.png: 传统算法误差箱线图（椭圆/阈值/径向）")
    print("  - fig2_error_boxplot_with_yolo.png: 含YOLOv11误差箱线图（4种算法）")
    print("  - fig3_time_barplot.png: 耗时对比柱状图")
    print("  - fig3_time_barplot_log.png: 耗时对比柱状图（对数坐标）")
    print("=" * 60)


if __name__ == "__main__":
    main()