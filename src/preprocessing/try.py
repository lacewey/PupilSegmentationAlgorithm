import os

# 项目根目录
base_dir = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/yolo"

# 需要创建的目录
dirs = [
    "images/train",
    "images/val",
    "images/test",
    "labels/train",
    "labels/val",
    "labels/test"
]

for d in dirs:
    full_path = os.path.join(base_dir, d)
    os.makedirs(full_path, exist_ok=True)
    print(f"创建: {full_path}")

print("目录创建完成！")