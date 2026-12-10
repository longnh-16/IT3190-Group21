================================================================================
HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY CHƯƠNG TRÌNH (IT3190 - NHÓM 21)
Đề tài: Hệ thống Cảnh báo sớm Nguy cơ Thôi học và Kết quả Học tập Sinh viên
        ứng dụng kiến trúc học máy Stacking Ensemble 2 tầng
================================================================================

1. YÊU CẦU MÔI TRƯỜNG HỆ THỐNG
--------------------------------------------------------------------------------
- Hệ điều hành: Windows 10/11, macOS hoặc Linux.
- Ngôn ngữ: Python >= 3.11 (khuyến nghị 3.11 hoặc 3.12).
- Trình quản lý gói: pip hoặc conda.
- Trình duyệt Web hiện đại (Chrome, Edge, Firefox) để chạy giao diện Streamlit.

2. CÁC GÓI PHẦN MỀM & THƯ VIỆN SỬ DỤNG (theo requirements.txt)
--------------------------------------------------------------------------------
- numpy >= 1.26.0          : Tính toán ma trận, mảng số học.
- pandas >= 2.1.0          : Đọc/xử lý dữ liệu bảng (CSV, DataFrame).
- scikit-learn >= 1.4.0    : ColumnTransformer, RobustScaler, RandomForestClassifier,
                             SVC, LogisticRegression, GridSearchCV, StratifiedKFold,
                             bộ thước đo đánh giá (F1-Macro, Recall, Confusion Matrix).
- xgboost >= 2.0.0         : Mô hình Gradient Boosting đa lớp XGBClassifier.
- statsmodels >= 0.14.0    : Tính chỉ số đa cộng tuyến VIF trong giai đoạn EDA.
- scipy >= 1.11.0          : Kiểm định tương quan hạng Spearman.
- matplotlib >= 3.8.0      : Vẽ biểu đồ EDA và biểu đồ xu hướng rủi ro theo thời gian.
- seaborn >= 0.13.0        : Vẽ heatmap tương quan, boxplot và confusion matrix.
- plotly >= 5.18.0         : Vẽ biểu đồ đồng hồ Gauge P(Dropout) và biểu đồ cột tương tác.
- streamlit >= 1.35.0      : Framework xây dựng ứng dụng Web Dashboard tương tác.
- joblib >= 1.3.0          : Lưu trữ và tải nhanh các đối tượng mô hình (.pkl).
- nbformat >= 5.9.0, nbclient >= 0.9.0, ipykernel >= 6.29.0 : Chạy Jupyter Notebooks.

3. CẤU TRÚC THƯ MỤC MÃ NGUỒN
--------------------------------------------------------------------------------
IT3190-Group21/
|-- data/
|   |-- raw/data.csv                                 : Dữ liệu gốc UCI #697 (4.424 mẫu)
|   `-- processed/train_data_cleaned.csv             : Tập Train Stratified 80% (3.539 mẫu)
|   `-- processed/test_data_cleaned.csv              : Tập Test Stratified 20% (885 mẫu)
|-- notebooks/
|   |-- 01_Data_Exploration_EDA.ipynb                : EDA, Spearman, VIF, Feature Engineering
|   `-- 02_Scaling&Model_Training_Stacking.ipynb     : Scaling, GridSearchCV, Stacking N x 6
|-- models/
|   `-- metrics_summary.json                         : Kết quả đánh giá & trọng số meta_model.coef_
|-- train_pipeline.py                                : Script huấn luyện end-to-end tái lập pipeline
|-- app.py                                           : Ứng dụng Web Dashboard Streamlit
|-- preprocessor.pkl                                 : Bộ tiền xử lý ColumnTransformer đã fit
|-- model_stacking.pkl                               : Mô hình Stacking Ensemble 2 tầng đã huấn luyện
|-- requirements.txt                                 : Danh sách thư viện Python
|-- Report - Group 21.pdf                            : Tài liệu báo cáo chi tiết đồ án
|-- README.md                                        : Tài liệu tổng quan dự án
`-- readme.txt                                       : Tệp hướng dẫn cài đặt & sử dụng này

4. HƯỚNG DẪN CÀI ĐẶT
--------------------------------------------------------------------------------
Bước 1: Giải nén gói mã nguồn và mở Terminal / PowerShell tại thư mục gốc dự án:
    cd IT3190-Group21

Bước 2: (Khuyến nghị) Tạo và kích hoạt môi trường ảo Python:
  - Trên Windows (PowerShell):
      python -m venv .venv
      .\.venv\Scripts\Activate.ps1
  - Trên macOS / Linux:
      python3 -m venv .venv
      source .venv/bin/activate

Bước 3: Cài đặt toàn bộ các gói thư viện cần thiết:
    pip install -r requirements.txt

5. HƯỚNG DẪN CHẠY CHƯƠNG TRÌNH
--------------------------------------------------------------------------------
A. Chạy ngay ứng dụng Web Dashboard (sử dụng mô hình đã huấn luyện sẵn):
    streamlit run app.py
   -> Mở trình duyệt tại địa chỉ: http://localhost:8501

B. Huấn luyện lại toàn bộ Pipeline từ dữ liệu gốc (tùy chọn, mất ~1-2 phút):
    python train_pipeline.py
   Lệnh này tự động thực hiện:
   1. Đọc data/raw/data.csv, tạo 3 biến dẫn xuất và chia Stratified 80/20 -> data/processed/.
   2. Fit ColumnTransformer (RobustScaler + passthrough) trên tập Train.
   3. GridSearchCV 5-Fold Stratified cho RandomForest, XGBoost (sample_weight), SVC.
   4. Tạo ma trận OOF N x 6 (lược bỏ *_prob_2) và tối ưu Meta-Model LogisticRegression
      theo neg_log_loss (C = 1.0).
   5. Xuất mới preprocessor.pkl, model_stacking.pkl và models/metrics_summary.json.

C. Chạy lại hai Jupyter Notebooks phân tích & trực quan hóa (tùy chọn):
    jupyter notebook notebooks/01_Data_Exploration_EDA.ipynb
    jupyter notebook notebooks/02_Scaling&Model_Training_Stacking.ipynb

6. HƯỚNG DẪN SỬ DỤNG NHANH GIAO DIỆN WEB DASHBOARD (app.py)
--------------------------------------------------------------------------------
1. Tại thanh bên (Sidebar): Nhập thông tin sinh viên (Họ tên, MSSV, Lớp) và chọn
   thang điểm nhập (Thang 20 UCI, Thang 10 Việt Nam hoặc Thang 4.0 GPA HUST).
2. Nhập 14 thông số đầu vào trên 3 thẻ ngang (Hồ sơ & Tài chính, Học kỳ 1, Học kỳ 2).
   3 đặc trưng dẫn xuất (pass_rate_sem1, pass_rate_sem2, grade_trend) được tính tự động.
3. Nhấn nút "PHÂN TÍCH NGUY CƠ THÔI HỌC" để xem:
   - Biểu đồ Gauge P(Dropout) x 100% (Xanh <30%, Vàng 30-60%, Đỏ >=60%).
   - Biểu đồ phân phối xác suất 3 lớp (Dropout / Enrolled / Graduate).
   - Bảng tín hiệu rủi ro và xác suất chi tiết từ 3 Base Models.
4. Theo dõi lịch sử lưu tự động vào prediction_logs.json, xem biểu đồ xu hướng và
   tải báo cáo CSV/JSON tại 3 tab quản trị phía dưới trang.

7. NGUỒN DỮ LIỆU & THÀNH PHẦN KẾ THỪA
--------------------------------------------------------------------------------
- Bộ dữ liệu: Predict Students' Dropout and Academic Success (UCI Machine Learning
  Repository, Dataset ID #697, Realinho et al., 2022, CC BY 4.0).
  URL: https://archive.ics.uci.edu/dataset/697
- Các thuật toán lõi và giao diện sử dụng thư viện mã nguồn mở nêu tại Mục 2.
- Pipeline tiền xử lý, kỹ thuật đặc trưng, cơ chế OOF Stacking N x 6 có trọng số mẫu
  và ứng dụng Dashboard Streamlit được Nhóm 21 tự thiết kế và cài đặt.
