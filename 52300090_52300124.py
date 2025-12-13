from ultralytics import YOLO
from Evaluate import save_tracking_results_mot_format, evaluate_tracking, compare_tracking_algorithms
import yaml
import os
import ultralytics

# ============================================================================
# PHẦN 1: KHỞI TẠO MODEL
# ============================================================================
model = YOLO("yolo11m.pt")

# ============================================================================
# PHẦN 2: ĐỌC CẤU HÌNH TRACKER MẶC ĐỊNH
# ============================================================================
def read_tracker_yaml(filename):
    """Đọc và in nội dung file cấu hình tracker"""
    package_path = os.path.dirname(ultralytics.__file__)
    trackers_path = os.path.join(package_path, 'cfg', 'trackers')
    full_path = os.path.join(trackers_path, filename)
    
    print(f"\n{'='*15} {filename} {'='*15}")
    print(f"📂 Đường dẫn: {full_path}\n")
    
    if os.path.exists(full_path):
        with open(full_path, 'r') as f:
            print(f.read())
    else:
        print(f"❌ Không tìm thấy file tại: {full_path}")

print("\n" + "="*60)
print("ĐỌC CẤU HÌNH TRACKER MẶC ĐỊNH")
print("="*60)
read_tracker_yaml('bytetrack.yaml')
read_tracker_yaml('botsort.yaml')

# ============================================================================
# PHẦN 3: TẠO CẤU HÌNH BYTETRACK TÙY CHỈNH
# ============================================================================
print("\n" + "="*60)
print("TẠO CẤU HÌNH BYTETRACK TÙY CHỈNH")
print("="*60)

custom_bytetrack_params = {
    'tracker_type': 'bytetrack',
    'track_high_thresh': 0.2,
    'track_low_thresh': 0.05,
    'new_track_thresh': 0.4,
    'track_buffer': 80,
    'match_thresh': 0.6,
    'fuse_score': True
}

os.makedirs('ModelImprovement/ByteTrack', exist_ok=True)
with open('ModelImprovement/ByteTrack/custom_bytetrack.yaml', 'w') as f:
    yaml.dump(custom_bytetrack_params, f)
print("✅ Đã tạo file: ModelImprovement/ByteTrack/custom_bytetrack.yaml")

# ============================================================================
# PHẦN 4: KIỂM TRA FILE ĐÁNH GIÁ TỪ BOXMOT
# ============================================================================
print("\n" + "="*60)
print("KIỂM TRA FILE ĐÁNH GIÁ TỪ BOXMOT")
print("="*60)

file_paths = [
    "ModelImprovement/BotSORT/eval/track-video11-resnet50.txt",
    "ModelImprovement/BotSORT/eval/track-video13-resnet50.txt"
]

for path in file_paths:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy: {path}\n"
            "Vui lòng truy cập và download 2 file đánh giá:\n"
            "https://colab.research.google.com/drive/1D0f9AY8L6H6vFJWRNB8Pq8kR6bDAW5ww?usp=sharing"
        )
    print(f"✅ Đã kiểm tra: {path}")

print("--- Tất cả file đều tồn tại. Tiếp tục xử lý... ---")

# ============================================================================
# PHẦN 5: CHẠY TRACKING VỚI BYTETRACK MẶC ĐỊNH
# ============================================================================
print("\n" + "="*60)
print("CHẠY BYTETRACK VỚI THAM SỐ MẶC ĐỊNH")
print("="*60)

os.makedirs("ModelBasic/ByteTrack/eval", exist_ok=True)

results_bytetrack_11 = model.track(
    source="MOT17-11-SDP.mp4",
    tracker="bytetrack.yaml",
    classes=[0],
    save=True,
    show=False
)

results_bytetrack_13 = model.track(
    source="MOT17-13-SDP.mp4",
    tracker="bytetrack.yaml",
    classes=[0],
    save=True,
    show=False
)

save_tracking_results_mot_format(results_bytetrack_11, "ModelBasic/ByteTrack/eval/MOT17-11-SDP.txt")
save_tracking_results_mot_format(results_bytetrack_13, "ModelBasic/ByteTrack/eval/MOT17-13-SDP.txt")

# ============================================================================
# PHẦN 6: CHẠY TRACKING VỚI BYTETRACK TÙY CHỈNH
# ============================================================================
print("\n" + "="*60)
print("CHẠY BYTETRACK VỚI THAM SỐ TÙY CHỈNH")
print("="*60)

os.makedirs("ModelImprovement/ByteTrack/eval", exist_ok=True)

results_bytetrack_custom_11 = model.track(
    source="MOT17-11-SDP.mp4",
    tracker="ModelImprovement/ByteTrack/custom_bytetrack.yaml",
    classes=[0],
    save=True,
    show=False
)

results_bytetrack_custom_13 = model.track(
    source="MOT17-13-SDP.mp4",
    tracker="ModelImprovement/ByteTrack/custom_bytetrack.yaml",
    classes=[0],
    save=True,
    show=False
)

save_tracking_results_mot_format(results_bytetrack_custom_11, "ModelImprovement/ByteTrack/eval/MOT17-11-SDP.txt")
save_tracking_results_mot_format(results_bytetrack_custom_13, "ModelImprovement/ByteTrack/eval/MOT17-13-SDP.txt")

# ============================================================================
# PHẦN 7: CHẠY TRACKING VỚI BOTSORT
# ============================================================================
print("\n" + "="*60)
print("CHẠY BOTSORT")
print("="*60)

os.makedirs("ModelBasic/BotSORT/eval", exist_ok=True)

results_botsort_11 = model.track(
    source="MOT17-11-SDP.mp4",
    tracker="botsort.yaml",
    classes=[0],
    save=True,
    show=False
)

results_botsort_13 = model.track(
    source="MOT17-13-SDP.mp4",
    tracker="botsort.yaml",
    classes=[0],
    save=True,
    show=False
)

save_tracking_results_mot_format(results_botsort_11, "ModelBasic/BotSORT/eval/MOT17-11-SDP.txt")
save_tracking_results_mot_format(results_botsort_13, "ModelBasic/BotSORT/eval/MOT17-13-SDP.txt")

# ============================================================================
# PHẦN 8: ĐÁNH GIÁ KẾT QUẢ
# ============================================================================
print("\n" + "="*60)
print("ĐÁNH GIÁ KẾT QUẢ")
print("="*60)

# Đánh giá ByteTrack mặc định
print("\n--- ByteTrack Mặc Định - Video 11 ---")
evaluate_tracking("MOT17/MOT17-11-SDP/gt/gt.txt", "ModelBasic/ByteTrack/eval/MOT17-11-SDP.txt")

print("\n--- ByteTrack Mặc Định - Video 13 ---")
evaluate_tracking("MOT17/MOT17-13-SDP/gt/gt.txt", "ModelBasic/ByteTrack/eval/MOT17-13-SDP.txt")

# Đánh giá ByteTrack tùy chỉnh
print("\n--- ByteTrack Tùy Chỉnh - Video 11 ---")
evaluate_tracking("MOT17/MOT17-11-SDP/gt/gt.txt", "ModelImprovement/ByteTrack/eval/MOT17-11-SDP.txt")

print("\n--- ByteTrack Tùy Chỉnh - Video 13 ---")
evaluate_tracking("MOT17/MOT17-13-SDP/gt/gt.txt", "ModelImprovement/ByteTrack/eval/MOT17-13-SDP.txt")

# Đánh giá BotSORT
print("\n--- BotSORT - Video 11 ---")
evaluate_tracking("MOT17/MOT17-11-SDP/gt/gt.txt", "ModelBasic/BotSORT/eval/MOT17-11-SDP.txt")

print("\n--- BotSORT - Video 13 ---")
evaluate_tracking("MOT17/MOT17-13-SDP/gt/gt.txt", "ModelBasic/BotSORT/eval/MOT17-13-SDP.txt")

# Đánh giá BotSORT với Boxmot
print("\n--- BotSORT Boxmot - Video 11 ---")
evaluate_tracking("MOT17/MOT17-11-SDP/gt/gt.txt", "ModelImprovement/BotSORT/eval/track-video11-resnet50.txt")

print("\n--- BotSORT Boxmot - Video 13 ---")
evaluate_tracking("MOT17/MOT17-13-SDP/gt/gt.txt", "ModelImprovement/BotSORT/eval/track-video13-resnet50.txt")

# ============================================================================
# PHẦN 9: SO SÁNH CÁC THUẬT TOÁN
# ============================================================================
print("\n" + "="*60)
print("SO SÁNH CÁC THUẬT TOÁN")
print("="*60)

# So sánh ByteTrack: Mặc định vs Tùy chỉnh
print("\n--- So Sánh ByteTrack - Video 11 ---")
compare_tracking_algorithms(
    gt_path="MOT17/MOT17-11-SDP/gt/gt.txt",
    result_traking1="ModelBasic/ByteTrack/eval/MOT17-11-SDP.txt",
    name_traking1="Video 11 - ByteTrack - Old Parameters",
    result_traking2="ModelImprovement/ByteTrack/eval/MOT17-11-SDP.txt",
    name_traking2="New Parameters"
)

print("\n--- So Sánh ByteTrack - Video 13 ---")
compare_tracking_algorithms(
    gt_path="MOT17/MOT17-13-SDP/gt/gt.txt",
    result_traking1="ModelBasic/ByteTrack/eval/MOT17-13-SDP.txt",
    name_traking1="Video 13 - ByteTrack - Old Parameters",
    result_traking2="ModelImprovement/ByteTrack/eval/MOT17-13-SDP.txt",
    name_traking2="New Parameters"
)

# So sánh BotSORT: ModelBasic vs Boxmot
print("\n--- So Sánh BotSORT - Video 11 ---")
compare_tracking_algorithms(
    gt_path="MOT17/MOT17-11-SDP/gt/gt.txt",
    result_traking1="ModelBasic/BotSORT/eval/MOT17-11-SDP.txt",
    name_traking1="Video 11 - BotSORT - ModelBasic",
    result_traking2="ModelImprovement/BotSORT/eval/track-video11-resnet50.txt",
    name_traking2="Boxmot"
)

print("\n--- So Sánh BotSORT - Video 13 ---")
compare_tracking_algorithms(
    gt_path="MOT17/MOT17-13-SDP/gt/gt.txt",
    result_traking1="ModelBasic/BotSORT/eval/MOT17-13-SDP.txt",
    name_traking1="Video 13 - BotSORT - ModelBasic",
    result_traking2="ModelImprovement/BotSORT/eval/track-video13-resnet50.txt",
    name_traking2="Boxmot"
)

print("\n" + "="*60)
print("HOÀN THÀNH TẤT CẢ CÁC BƯỚC!")
print("="*60)
