"""
YOLOv11 训练脚本
使用 Ultralytics YOLO 库训练瞳孔检测模型
"""

import os
from ultralytics import YOLO

# =========================================================
# 配置路径
# =========================================================
PROJECT_ROOT = "/workspace/PupilSegmentationAlgorithm"
YAML_PATH = os.path.join(PROJECT_ROOT, "data/yolo/dataset.yaml")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("YOLOv11 训练")
print("=" * 60)

# 检查配置文件是否存在
if not os.path.exists(YAML_PATH):
    print(f"错误: 配置文件不存在 {YAML_PATH}")
    exit(1)

print(f"\n数据集配置: {YAML_PATH}")

# =========================================================
# 加载预训练模型
# =========================================================
print("\n[1/3] 加载预训练模型...")

# 使用 YOLOv11n (nano) 版本，速度快，适合小目标检测
# 可选: yolo11s.pt (small), yolo11m.pt (medium)
model = YOLO("yolo11n.pt")
print("  已加载: yolo11n.pt")

# =========================================================
# 训练模型
# =========================================================
print("\n[2/3] 开始训练...")

results = model.train(
    data=YAML_PATH,           # 数据集配置
    epochs=100,               # 训练轮数
    imgsz=640,                # 输入图像尺寸（与原始数据一致）
    batch=64,                 # 批次大小（根据显存调整）
    device=0,                 # GPU（0表示第一块GPU，CPU用'cpu'）
    workers=8,                # 数据加载线程数
    project=MODELS_DIR,       # 保存目录
    name="yolo11n_pupil",     # 实验名称
    exist_ok=True,            # 允许覆盖
    patience=20,              # 早停轮数
    seed=42,                  # 随机种子
    verbose=True              # 显示详细信息
)

print(f"\n  训练完成！模型保存在: {MODELS_DIR}/yolo11n_pupil")

# =========================================================
# 验证模型
# =========================================================
print("\n[3/3] 验证模型...")

# 加载最佳模型
best_model_path = os.path.join(MODELS_DIR, "yolo11n_pupil", "weights", "best.pt")
if os.path.exists(best_model_path):
    best_model = YOLO(best_model_path)
    val_results = best_model.val(data=YAML_PATH)
    print(f"\n  验证结果: {val_results}")
else:
    print(f"  警告: 未找到最佳模型 {best_model_path}")

print("\n✅ YOLOv11 训练完成！")
print(f"\n下一步: 测试YOLOv11模型")
print(f"   python src/deeplearning/test_yolo.py")