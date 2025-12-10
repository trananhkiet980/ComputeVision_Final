import numpy as np

# =============================================================================
# ĐOẠN CODE SỬA LỖI (FIX) CHO NUMPY 2.0
# Thư viện motmetrics cũ chưa tương thích với NumPy mới, nên cần dòng này
# để định nghĩa lại hàm asfarray đã bị xóa.
# =============================================================================
try:
    np.asfarray
except AttributeError:
    np.asfarray = lambda x: np.asarray(x, dtype=float)

# =============================================================================
# IMPORT CÁC THƯ VIỆN KHÁC (Sau khi đã vá lỗi ở trên)
# =============================================================================
import pandas as pd
import motmetrics as mm
import os
import matplotlib.pyplot as plt

def evaluate_tracking(gt_path, pred_path):
    """
    Đánh giá tracking performance so với ground truth
    
    Parameters:
    -----------
    gt_path : str - Đường dẫn đến file gt.txt của MOT17
    pred_path : str - Đường dẫn đến file kết quả tracking từ bước 3
    """
    
    # Kiểm tra file tồn tại
    if not os.path.exists(gt_path):
        print(f"❌ Không tìm thấy gt.txt: {gt_path}")
        return None
    if not os.path.exists(pred_path):
        print(f"❌ Không tìm thấy predictions: {pred_path}")
        return None
    
    try:
        # Load dữ liệu
        gt = mm.io.loadtxt(gt_path, fmt='mot16')
        pred = mm.io.loadtxt(pred_path, fmt='mot16')
        
        # Tính toán metrics
        acc = mm.utils.compare_to_groundtruth(gt, pred, 'iou', distth=0.5)
        mh = mm.metrics.create()
        
        # Tính toán tất cả metrics cần thiết
        summary = mh.compute(acc, 
            metrics=['num_frames', 'num_objects', 'num_predictions',
                    'mota', 'motp', 'idf1', 'precision', 'recall',
                    'num_switches', 'num_false_positives', 'num_misses',
                    'num_fragmentations', 'mostly_tracked', 'mostly_lost',
                    'num_unique_objects'],
            name='results')
        
        # In kết quả theo format yêu cầu
        print("\n" + "="*80)
        print("EVALUATION RESULTS")
        print("="*80)
        
        # Nhóm 1: Accuracy Metrics (Higher is better)
        print("\nACCURACY METRICS (Higher is better, Perfect=100%):")
        print("-" * 50)
        metrics_higher = {
            'MOTA': summary['mota'].iloc[0] * 100,
            'IDF1': summary['idf1'].iloc[0] * 100,
            'Rcll': summary['recall'].iloc[0] * 100,
            'Prcn': summary['precision'].iloc[0] * 100,
        }
        
        for name, value in metrics_higher.items():
            print(f"{name:10s}: {value:6.2f}%")
        
        # Nhóm 2: Error Metrics (Lower is better)
        print("\nERROR METRICS (Lower is better, Perfect=0):")
        print("-" * 50)
        metrics_lower = {
            'FP': int(summary['num_false_positives'].iloc[0]),
            'FN': int(summary['num_misses'].iloc[0]),
            'ID Sw.': int(summary['num_switches'].iloc[0]),
            'Frag': int(summary['num_fragmentations'].iloc[0]),
        }
        
        for name, value in metrics_lower.items():
            print(f"{name:10s}: {value:6d}")
        
        # Nhóm 3: Tracking Quality
        print("\nTRACKING QUALITY:")
        print("-" * 50)
        if 'num_objects' in summary.columns:
            num_objects = int(summary['num_objects'].iloc[0])
            mt = int(summary['mostly_tracked'].iloc[0]) if 'mostly_tracked' in summary.columns else 0
            ml = int(summary['mostly_lost'].iloc[0]) if 'mostly_lost' in summary.columns else 0
            
            print(f"MT: {mt:3d} ({mt/num_objects*100:.1f}%) - Mostly tracked targets")
            print(f"ML: {ml:3d} ({ml/num_objects*100:.1f}%) - Mostly lost targets")
        
        # Thống kê
        print("\nSTATISTICS:")
        print("-" * 50)
        print(f"Frames:      {int(summary['num_frames'].iloc[0]):6d}")
        print(f"GT Objects:  {int(summary['num_objects'].iloc[0]):6d}")
        print(f"Predictions: {int(summary['num_predictions'].iloc[0]):6d}")
        
        # Tính FAF (False Alarms per Frame)
        if 'num_frames' in summary.columns:
            faf = summary['num_false_positives'].iloc[0] / summary['num_frames'].iloc[0]
            print(f"FAF:         {faf:.3f} - False alarms per frame")
        
        return summary
        
    except Exception as e:
        print(f"❌ Lỗi khi đánh giá: {str(e)}")
        return None
def draw_chart_helper(df, metrics_list, title, ax):
    """
    Hàm phụ trợ: Vẽ biểu đồ cột đôi KHÔNG CHUẨN HÓA (Vẽ đúng tỉ lệ thực).
    """
    # Lọc metrics hợp lệ
    valid_metrics = [m for m in metrics_list if m in df.columns]
    
    if not valid_metrics:
        print(f"⚠️ Không có metrics nào hợp lệ: {title}")
        return

    # Lấy tên 2 thuật toán từ index của DataFrame
    algo_names = df.index.tolist()
    if len(algo_names) < 2:
        print("⚠️ Cần ít nhất 2 thuật toán để so sánh.")
        return
        
    name1, name2 = algo_names[0], algo_names[1]

    # Lấy dữ liệu GỐC (Raw values)
    vals1 = df.loc[name1, valid_metrics].values
    vals2 = df.loc[name2, valid_metrics].values
    
    x = np.arange(len(valid_metrics))
    width = 0.35
    
    # Vẽ cột với giá trị thực (Dynamic Label)
    rects1 = ax.bar(x - width/2, vals1, width, label=name1, color='#3498db', edgecolor='black', alpha=0.9)
    rects2 = ax.bar(x + width/2, vals2, width, label=name2, color='#e74c3c', edgecolor='black', alpha=0.9)
    
    # Tìm giá trị lớn nhất trong biểu đồ để đặt giới hạn trục Y cho đẹp
    max_y = max(max(vals1), max(vals2)) if len(vals1) > 0 else 100
    ax.set_ylim(0, max_y * 1.15) # Tăng thêm 15% chiều cao để chứa text
    
    # Hàm thêm text lên đỉnh cột
    def autolabel(rects):
        for rect, metric_name in zip(rects, valid_metrics):
            height = rect.get_height()
            # Format text: % nếu là nhóm Accuracy, còn lại là số thường
            if metric_name in ['MOTA', 'IDF1', 'Rcll', 'Prcn', 'MOTP']:
                label = f'{height:.1f}%'
            else:
                label = f'{int(height)}'
                
            ax.annotate(label,
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    # Trang trí
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(valid_metrics, fontsize=10, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(axis='y', linestyle='--', alpha=0.3)

def plot_accuracy_metrics(comparison_df, title=""):
    """Biểu đồ 1: Accuracy (Dạng phần trăm)"""
    metrics = ['MOTA', 'IDF1', 'Rcll', 'Prcn', 'MOTP']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    full_title = f"{title} - ACCURACY METRICS (%)" if title else '1. ACCURACY METRICS (%)'
    draw_chart_helper(comparison_df, metrics, full_title, ax)
    ax.set_ylabel('Percentage (%)')
    plt.tight_layout()
    plt.show()

def plot_count_metrics(comparison_df, title=""):
    """Biểu đồ 2: General Counts (Số lượng lớn)"""
    metrics = ['GT Objects', 'Predictions', 'FP', 'FN']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    full_title = f"{title} - GENERAL COUNTS" if title else '2. GENERAL COUNTS (Objects/Errors)'
    draw_chart_helper(comparison_df, metrics, full_title, ax)
    ax.set_ylabel('Count (Quantity)')
    plt.tight_layout()
    plt.show()

def plot_quality_metrics(comparison_df, title=""):
    """Biểu đồ 3: Quality & Switches"""
    metrics = ['MT', 'ML', 'ID Sw.', 'Frag']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    full_title = f"{title} - QUALITY & SWITCHES" if title else '3. QUALITY & SWITCHES'
    draw_chart_helper(comparison_df, metrics, full_title, ax)
    ax.set_ylabel('Count (Quantity)')
    plt.tight_layout()
    plt.show()

def compare_tracking_algorithms(gt_path, result_traking1, name_traking1, result_traking2, name_traking2):
    """
    Hàm chính: Tính toán và gọi 3 hàm vẽ với tham số động
    """
    # 1. Kiểm tra file
    files = {
        'Ground Truth': gt_path, 
        name_traking1: result_traking1, 
        name_traking2: result_traking2
    }
    
    for name, path in files.items():
        if not os.path.exists(path):
            print(f"❌ Không tìm thấy file {name}: {path}")
            return None
    
    try:
        # 2. Load và Tính toán
        gt = mm.io.loadtxt(gt_path, fmt='mot16')
        results = {}
        
        algo_list = [
            (name_traking1, result_traking1), 
            (name_traking2, result_traking2)
        ]
        
        for algo_name, pred_path in algo_list:
            pred = mm.io.loadtxt(pred_path, fmt='mot16')
            acc = mm.utils.compare_to_groundtruth(gt, pred, 'iou', distth=0.5)
            mh = mm.metrics.create()
            summary = mh.compute(acc, metrics=['num_frames', 'num_objects', 'num_predictions',
                                               'mota', 'motp', 'idf1', 'precision', 'recall',
                                               'num_switches', 'num_false_positives', 'num_misses',
                                               'num_fragmentations', 'mostly_tracked', 'mostly_lost'], 
                                 name='results')
            
            # Lưu kết quả
            results[algo_name] = {
                'MOTA': float(summary['mota'].iloc[0] * 100),
                'IDF1': float(summary['idf1'].iloc[0] * 100),
                'Rcll': float(summary['recall'].iloc[0] * 100),
                'Prcn': float(summary['precision'].iloc[0] * 100),
                'MOTP': float(summary['motp'].iloc[0] * 100),
                'FP': int(summary['num_false_positives'].iloc[0]),
                'FN': int(summary['num_misses'].iloc[0]),
                'ID Sw.': int(summary['num_switches'].iloc[0]),
                'Frag': int(summary['num_fragmentations'].iloc[0]),
                'MT': int(summary['mostly_tracked'].iloc[0]),
                'ML': int(summary['mostly_lost'].iloc[0]),
                'GT Objects': int(summary['num_objects'].iloc[0]),
                'Predictions': int(summary['num_predictions'].iloc[0])
            }
            
        comparison_df = pd.DataFrame(results).T
        
        # 3. In bảng số liệu
        print("\n" + "="*60)
        print("KẾT QUẢ SỐ LIỆU (RAW DATA)")
        print("="*60)
        print(comparison_df.T)
        
        # Định nghĩa tiêu đề chung
        chart_title = f"{name_traking1} vs {name_traking2} Comparison"

        # 4. Gọi 3 hàm vẽ riêng biệt
        print("\n📊 Đang vẽ biểu đồ 1: Accuracy...")
        plot_accuracy_metrics(comparison_df, title=chart_title)
        
        print("📊 Đang vẽ biểu đồ 2: General Counts...")
        plot_count_metrics(comparison_df, title=chart_title)

        print("📊 Đang vẽ biểu đồ 3: Quality & Switches...")
        plot_quality_metrics(comparison_df, title=chart_title)
        
        return comparison_df

    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")
        import traceback
        traceback.print_exc()
        return None
    
import os
import numpy as np

# ==================== BƯỚC 3: Hàm lưu kết quả tracking ====================
def save_tracking_results_mot_format(results, output_path):
    """
    Lưu kết quả tracking theo format MOT Challenge
    Format: frame,id,x,y,w,h,conf,-1,-1,-1
    TỰ ĐỘNG TẠO FOLDER NẾU CHƯA TỒN TẠI
    """
    # Tạo folder cha nếu chưa tồn tại
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"📁 Đã tạo folder: {output_dir}")

    with open(output_path, 'w') as f:
        frame_id = 1

        for frame_result in results:
            if hasattr(frame_result, 'boxes') and frame_result.boxes is not None:
                boxes = frame_result.boxes

                # Kiểm tra xem có track ids không
                if hasattr(boxes, 'id') and boxes.id is not None:
                    track_ids = boxes.id.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()

                    # Lấy tọa độ bounding box (định dạng xywh)
                    xywh = boxes.xywh.cpu().numpy()

                    for i in range(len(track_ids)):
                        track_id = int(track_ids[i])
                        conf = float(confs[i])
                        x_center, y_center, w, h = xywh[i]

                        # Chuyển từ center sang top-left
                        x = x_center - w/2
                        y = y_center - h/2

                        # Đảm bảo tọa độ không âm
                        x = max(x, 0)
                        y = max(y, 0)

                        # Ghi vào file
                        line = (f"{frame_id},{track_id},"
                               f"{x:.2f},{y:.2f},"
                               f"{w:.2f},{h:.2f},"
                               f"{conf:.6f},-1,-1,-1\n")
                        f.write(line)

            frame_id += 1

    print(f"✅ Đã lưu kết quả: {output_path} ({frame_id-1} frames)")

