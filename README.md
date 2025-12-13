## 📂 Project Structure & File Description

Dưới đây là mô tả chi tiết cho các file và notebook trong repository:

### 🔄 Data Preprocessing
- **ConvertImagesToVideo.ipynb**  
  Notebook dùng để chuyển chuỗi ảnh thành video.  
  Do dataset **MOT17** cung cấp dữ liệu ở dạng ảnh theo frame, bước này giúp chuyển đổi dữ liệu sang định dạng video để thuận tiện cho việc tracking và đánh giá.

### 📊 Evaluation
- **Evaluate.py**  
  Chứa các hàm phục vụ:
  - Đánh giá kết quả tracking
  - Chuyển đổi kết quả sang **định dạng chuẩn MOT Challenge**
  - Tạo các file cần thiết để sử dụng với các công cụ đánh giá MOT (ví dụ: TrackEval)

### 🤖 Model Implementation
- **ModelBasic.ipynb**  
  Notebook chứa mã nguồn của mô hình tracking với **bộ tham số cơ bản (baseline)**, dùng làm mốc so sánh ban đầu.

- **ModelImprovement.ipynb**  
  Notebook chứa mã nguồn của mô hình tracking với **các tham số được cải thiện** so với mô hình cơ bản nhằm nâng cao chất lượng tracking.

- **ModelBasic_BotSORT.py**  
  File Python được tách ra từ `ModelBasic.ipynb`, triển khai mô hình **baseline** sử dụng **BotSORT** cho bài toán Multi-Object Tracking.

- **ModelBasic_ByteTrack.py**  
  File Python được tách ra từ `ModelBasic.ipynb`, triển khai mô hình **baseline** sử dụng **ByteTrack** để so sánh với BotSORT trong cùng điều kiện tham số.

- **ModelImprovement_BotSORT.py**  
  File Python được tách ra từ `ModelImprovement.ipynb`, triển khai mô hình với **tham số cải thiện** kết hợp **BotSORT** nhằm đánh giá hiệu quả nâng cấp mô hình.

- **ModelImprovement_ByteTrack.py**  
  File Python được tách ra từ `ModelImprovement.ipynb`, triển khai mô hình với **tham số cải thiện** kết hợp **ByteTrack**, phục vụ so sánh toàn diện giữa hai phương pháp tracking.

### 🗂️ Dataset Configuration
- **datasets_MOT17.txt**  
  File cấu hình dữ liệu, sử dụng hai sequence:
  - `MOT17-11-SDP`
  - `MOT17-13-SDP`

### 🧠 Re-Identification Model
- **reid_resnet50.txt**  
  Chứa thông tin về mô hình ReID **ResNet50** được tải từ Model Zoo của Kaiyang Zhou:  
  👉 https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO

### 📈 Experimental Results
- **result_ModelBasic.txt**  
- **result_ModelImprovement.txt**  

  Hai file này chứa **link Google Drive** dẫn tới:
  - Video kết quả tracking
  - Các file output cần thiết để đánh giá theo chuẩn MOT

### 🎥 Input Videos
- **video1.txt**  
- **video2.txt**  

  Chứa thông tin về **hai video đầu vào** được sử dụng trong quá trình thử nghiệm và đánh giá mô hình.
