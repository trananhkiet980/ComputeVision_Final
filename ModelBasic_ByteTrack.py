from ultralytics import YOLO

model = YOLO("yolo11m.pt")

from Evaluate import save_tracking_results_mot_format

# Tham số cấu hình mặc định
import os
import ultralytics

# 1. Xác định vị trí cài đặt của ultralytics trong môi trường này
package_path = os.path.dirname(ultralytics.__file__)
trackers_path = os.path.join(package_path, 'cfg', 'trackers')

# Hàm đọc và in file
def read_tracker_yaml(filename):
    full_path = os.path.join(trackers_path, filename)
    print(f"\n{'='*15} {filename} {'='*15}")
    print(f"📂 Đường dẫn: {full_path}\n")
    
    if os.path.exists(full_path):
        with open(full_path, 'r') as f:
            print(f.read())
    else:
        print(f"❌ Không tìm thấy file tại: {full_path}")

# 2. In nội dung file
read_tracker_yaml('bytetrack.yaml')

# ByteTrack tracking
results_bytetrack_11 = model.track(
    source="MOT17-11-SDP.mp4",
    tracker="bytetrack.yaml",
    classes=[0],       # Chỉ detect + track người
    save=True,
    show=False
)

results_bytetrack_13 = model.track(
    source="MOT17-13-SDP.mp4",
    tracker="bytetrack.yaml",
    classes=[0],       # Chỉ detect + track người
    save=True,
    show=False
)


# ByteTrack video 11
save_tracking_results_mot_format(
    results_bytetrack_11,
    "ModelBasic/ByteTrack/eval/ByteTrack/MOT17-11-SDP.txt"
)

# ByteTrack video 13
save_tracking_results_mot_format(
    results_bytetrack_13,
    "ModelBasic/ByteTrack/eval/ByteTrack/MOT17-13-SDP.txt"
)

from Evaluate import evaluate_tracking


gt_path = "MOT17\MOT17-11-SDP\gt\gt.txt"
pred_path = "ModelBasic\ByteTrack\eval\MOT17-11-SDP.txt"

results = evaluate_tracking(gt_path, pred_path)


gt_path = "MOT17\MOT17-13-SDP\gt\gt.txt"
pred_path = "ModelBasic\ByteTrack\eval\MOT17-13-SDP.txt"

results = evaluate_tracking(gt_path, pred_path)
