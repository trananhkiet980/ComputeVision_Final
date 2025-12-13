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

## Cần truy cập chạy và dowload 2 file đánh giá
## https://colab.research.google.com/drive/1D0f9AY8L6H6vFJWRNB8Pq8kR6bDAW5ww?usp=sharing
# Danh sách file cần kiểm tra
file_paths = [
    "ModelImprovement/BotSORT/eval/track-video11-resnet50.txt",
    "ModelImprovement/BotSORT/eval/track-video13-resnet50.txt"
]

for path in file_paths:
    if not os.path.exists(path):
        # Lệnh này sẽ dừng chương trình NGAY LẬP TỨC và báo lỗi
        raise FileNotFoundError(f"Không tìm thấy: {path} vui lòng truy cập \n https://colab.research.google.com/drive/1D0f9AY8L6H6vFJWRNB8Pq8kR6bDAW5ww?usp=sharing chạy và dowload 2 file đánh giá")
    
    print(f"✅ Đã kiểm tra: {path}")

# Đoạn code dưới này sẽ KHÔNG chạy nếu có bất kỳ file nào thiếu
print("--- Tất cả file đều tồn tại. Tiếp tục xử lý... ---")
from Evaluate import evaluate_tracking

gt_path = "MOT17\MOT17-11-SDP\gt\gt.txt"
pred_path = "ModelImprovement/BotSORT/eval/track-video11-resnet50.txt"

results = evaluate_tracking(gt_path, pred_path)

gt_path = "MOT17\MOT17-13-SDP\gt\gt.txt"
pred_path = "ModelImprovement/BotSORT/eval/track-video13-resnet50.txt"

results = evaluate_tracking(gt_path, pred_path)


from Evaluate import compare_tracking_algorithms

# Sử dụng hàm mới để so sánh
results = compare_tracking_algorithms(
    gt_path = "MOT17\MOT17-11-SDP\gt\gt.txt",          # File ground truth
    result_traking1="ModelBasic\BotSORT\eval\MOT17-11-SDP.txt",  # Kết quả ByteTrack
    name_traking1="Video 11 - BotSORT - ModelBasic",
    result_traking2="ModelImprovement/BotSORT/eval/track-video11-resnet50.txt",       # Kết quả BotSORT
    name_traking2="Boxmot",   
)

# Sử dụng hàm mới để so sánh
results = compare_tracking_algorithms(
    gt_path = "MOT17\MOT17-13-SDP\gt\gt.txt",          # File ground truth
    result_traking1="ModelBasic\BotSORT\eval\MOT17-13-SDP.txt",  # Kết quả ByteTrack
    name_traking1="Video 13 - BotSORT - ModelBasic",
    result_traking2="ModelImprovement/BotSORT/eval/track-video13-resnet50.txt",       # Kết quả BotSORT
    name_traking2="Boxmot",   
)
