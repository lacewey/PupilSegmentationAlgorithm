import os
import cv2
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

TOLERANCE = 10

def load_bbox(json_path):
    """加载瞳孔边界框"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for shape in data.get('shapes',[]):
        if shape['label']=='pupil_contour':
            points = shape['points']
            x1,y1 = points[0]
            x2,y2 = points[1]
            return (int(min(x1,x2)), int(min(y1,y2)), int(max(x1,x2)), int(max(y1,y2)))
    return None

def detect_threshold(image, bbox):
    x1,y1,x2,y2 = bbox
    roi = image[y1:y2, x1:x2]
    roi_blur = cv2.GaussianBlur(roi, (5,5),0)
    hist = cv2.calcHist([roi_blur],[0],None,[256],[0,256]).flatten()
    cumsum = np.cumsum(hist)
    total = roi.size
    thresh = next((i for i in range(256) if cumsum[i]/total>=0.2), 0)
    _, binary = cv2.threshold(roi_blur, thresh, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,kernel)
    contours,_ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M['m00']==0: return None
    cx = int(M['m10']/M['m00'])
    cy = int(M['m01']/M['m00'])
    return (x1+cx, y1+cy)

# --------------------------
PROCESSED_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/data/processed"
RESULTS_DIR = "D:/Users/HUAWEI/PycharmProjects/PupilSegmentationAlgorithm/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

test_set = pd.read_csv(os.path.join(PROCESSED_DIR,"test_set.csv"))
results = []

for _, row in tqdm(test_set.iterrows(), total=len(test_set)):
    img = cv2.imread(row['image_path'], cv2.IMREAD_GRAYSCALE)
    bbox = load_bbox(row['image_path'].replace("images","labels").replace(".jpg",".json"))
    if img is None or bbox is None:
        results.append({'image_id':row['image_id'],'condition':row['condition'],'success':False,'error_px':None})
        continue
    center = detect_threshold(img, bbox)
    if center is None:
        results.append({'image_id':row['image_id'],'condition':row['condition'],'success':False,'error_px':None})
        continue
    error = np.hypot(center[0]-row['pupil_center_x'], center[1]-row['pupil_center_y'])
    results.append({'image_id':row['image_id'],'condition':row['condition'],'success':True,'error_px':error})

df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR,"threshold_results.csv"),index=False)

# =========================================================
# 指标计算
# =========================================================
for cond in ['normal','transition','head_pose']:
    sub = df[df['condition']==cond]
    total = len(sub)
    success_mask = sub['success']==True
    tp = (success_mask & (sub['error_px']<=TOLERANCE)).sum()
    fp = (success_mask & (sub['error_px']>TOLERANCE)).sum()
    fn = (~success_mask).sum()
    precision = tp/(tp+fp) if (tp+fp)>0 else 0
    recall = tp/(tp+fn) if (tp+fn)>0 else 0
    f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
    errors = sub[success_mask]['error_px'].dropna()
    print(f"\n【{cond}】")
    print(f"样本数: {total}, TP: {tp}, FP: {fp}, FN: {fn}")
    print(f"精确率: {precision*100:.2f}%, 召回率: {recall*100:.2f}%, F1: {f1*100:.2f}%")
    print(f"平均误差: {errors.mean():.2f}px, 中位数: {errors.median():.2f}px, 最大误差: {errors.max():.2f}px")