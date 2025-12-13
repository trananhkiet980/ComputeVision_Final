from ultralytics import YOLO

model = YOLO("yolo11m.pt")

from Evaluate import save_tracking_results_mot_format

import yaml
from ultralytics import YOLO
import os

# 1. Tạo file cấu hình custom với các tham số bạn mong muốn
custom_bytetrack_params = {
    'tracker_type': 'bytetrack',
    'track_high_thresh': 0.2,   
    'track_low_thresh': 0.05,    
    'new_track_thresh': 0.4,    # Thường nên để >= track_high_thresh
    'track_buffer': 80,         
    'match_thresh': 0.6,       
    'fuse_score': True          
}

# Lưu nội dung này vào file 'custom_bytetrack.yaml'
with open('ModelImprovement/ByteTrack/custom_bytetrack.yaml', 'w') as f:
    yaml.dump(custom_bytetrack_params, f)

print("Đã tạo file cấu hình: ModelImprovement/ByteTrack/custom_bytetrack.yaml")

# ByteTrack tracking
results_bytetrack_11 = model.track(
    source="MOT17-11-SDP.mp4",
    tracker="ModelImprovement/ByteTrack/custom_bytetrack.yaml",
    classes = [0],
    save=True,
    show=False
)

results_bytetrack_13 = model.track(
    source="MOT17-13-SDP.mp4",
    tracker="ModelImprovement/ByteTrack/custom_bytetrack.yaml",
    classes = [0],
    save=True,
    show=False
)


# ByteTrack video 11
save_tracking_results_mot_format(
    results_bytetrack_11,
    "ModelImprovement/ByteTrack/eval/MOT17-11-SDP.txt"
)

# ByteTrack video 13
save_tracking_results_mot_format(
    results_bytetrack_13,
    "ModelImprovement/ByteTrack/eval/MOT17-13-SDP.txt"
)

from Evaluate import evaluate_tracking

gt_path = "MOT17\MOT17-11-SDP\gt\gt.txt"
pred_path = "ModelImprovement\ByteTrack\eval\MOT17-11-SDP.txt"

results = evaluate_tracking(gt_path, pred_path)


gt_path = "MOT17\MOT17-13-SDP\gt\gt.txt"
pred_path = "ModelImprovement\ByteTrack\eval\MOT17-13-SDP.txt"

results = evaluate_tracking(gt_path, pred_path)


from Evaluate import compare_tracking_algorithms

# Sử dụng hàm mới để so sánh
results = compare_tracking_algorithms(
    gt_path = "MOT17\MOT17-11-SDP\gt\gt.txt",          # File ground truth
    result_traking1="ModelBasic\ByteTrack\eval\MOT17-11-SDP.txt",  # Kết quả ByteTrack
    name_traking1="Video 11 - Byte Track - Old Parameters",
    result_traking2="ModelImprovement\ByteTrack\eval\MOT17-11-SDP.txt",       # Kết quả BotSORT
    name_traking2="New Parameters",   
)

# Sử dụng hàm mới để so sánh
results = compare_tracking_algorithms(
    gt_path = "MOT17\MOT17-13-SDP\gt\gt.txt",          # File ground truth
    result_traking1="ModelBasic\ByteTrack\eval\MOT17-13-SDP.txt",  # Kết quả ByteTrack
    name_traking1="Video 13 - Byte Track - Old Parameters",
    result_traking2="ModelImprovement\ByteTrack\eval\MOT17-13-SDP.txt",       # Kết quả BotSORT
    name_traking2="New Parameters",   
)