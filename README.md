# Hệ thống Cảnh báo sớm Nguy cơ Thôi học & Kết quả Học tập Sinh viên (IT3190 - Group 21)

## Tổng quan Dự án (Project Overview)
Dự án xây dựng một hệ thống Học máy có giám sát (Supervised Learning) nhằm **dự báo sớm nguy cơ thôi học và phân loại kết quả học tập của sinh viên** dựa trên bộ dữ liệu chuẩn **Predict Students' Dropout and Academic Success** (UCI Machine Learning Repository #697 — **4.424 mẫu**, **36 đặc trưng gốc**, **3 lớp nhãn**):

- **`0 — Dropout` (~32.1%):** Nguy cơ thôi học.
- **`1 — Enrolled` (~17.9%):** Đang theo học / Chậm tiến độ (lớp thiểu số, khó phân loại nhất).
- **`2 — Graduate` (~49.9%):** Tốt nghiệp đúng hạn.

Để cân bằng hiệu năng tổng quát (`F1-Macro`) và khả năng phát hiện tối đa sinh viên có nguy cơ bỏ học (`Recall Dropout`), hệ thống áp dụng kiến trúc **Stacking Ensemble 2 tầng** kết hợp với **Feature Engineering** và giao diện trực quan bằng **Streamlit** dành cho Cố vấn học tập.

---

## Cấu trúc Thư mục (Project Structure)

```text
IT3190-Group21/
├── data/
│   ├── raw/
│   │   └── data.csv                                    # Bộ dữ liệu gốc UCI #697 (4.424 mẫu)
│   └── processed/
│       ├── train_data_cleaned.csv                      # Tập Train Stratified 80% (17 đặc trưng + Target)
│       └── test_data_cleaned.csv                       # Tập Test Stratified 20% (17 đặc trưng + Target)
├── notebooks/
│   ├── 01_Data_Exploration_EDA.ipynb                   # EDA, tương quan Spearman, VIF, Feature Engineering, Split 80/20
│   └── 02_Scaling&Model_Training_Stacking.ipynb        # ColumnTransformer, GridSearchCV 3 Base Models, Stacking N×6 & Evaluation
├── models/
│   └── metrics_summary.json                            # Lưu kết quả đánh giá & trọng số meta_model.coef_
├── app.py                                              # Ứng dụng Streamlit Dashboard Cảnh báo sớm
├── train_pipeline.py                                   # Script huấn luyện end-to-end tái lập toàn bộ pipeline
├── preprocessor.pkl                                    # Bộ tiền xử lý ColumnTransformer (RobustScaler + passthrough)
├── model_stacking.pkl                                  # Gói mô hình Stacking 2 tầng đã huấn luyện
├── requirements.txt                                    # Danh sách thư viện Python
├── README.md                                           # Tài liệu tổng quan dự án
└── readme.txt                                          # Hướng dẫn chi tiết cài đặt & chạy chương trình
```

---

## Kiến trúc Kỹ thuật (Technical Architecture)

### 1. Dữ liệu & Kỹ thuật Đặc trưng (14 biến gốc + 3 biến dẫn xuất = 17 đặc trưng)
- **Hồ sơ & Tài chính (6 biến):** `Age at enrollment`, `Gender`, `Scholarship holder`, `Tuition fees up to date`, `Debtor`, `Admission grade`.
- **Kết quả Học kỳ 1 (4 biến):** `Curricular units 1st sem (enrolled)`, `(approved)`, `(grade)`, `(evaluations)`.
- **Kết quả Học kỳ 2 (4 biến):** `Curricular units 2nd sem (enrolled)`, `(approved)`, `(grade)`, `(evaluations)`.
- **Feature Engineering (3 biến dẫn xuất cốt lõi):**
  - `pass_rate_sem1 = approved_1st / max(enrolled_1st, 1)`
  - `pass_rate_sem2 = approved_2nd / max(enrolled_2nd, 1)`
  - `grade_trend = grade_2nd - grade_1st`
- Các biến vĩ mô (`GDP`, `Inflation rate`, `Unemployment rate`) và biến học vụ đóng góp thấp (`credited`, `without evaluations`) được loại bỏ dựa trên phân tích tương quan Spearman và VIF.

### 2. Tiền xử lý (`ColumnTransformer`) — Chống rò rỉ dữ liệu
- Chia tập **Stratified 80/20** (`random_state=42`) **trước khi fit scaler**.
- Biến nhị phân (`Gender`, `Scholarship holder`, `Tuition fees up to date`, `Debtor`) $\to$ `passthrough`.
- 13 biến liên tục / đếm / dẫn xuất $\to$ `RobustScaler()` (bền vững với ngoại lai ở độ tuổi và số tín chỉ).

### 3. Stacking Ensemble 2 tầng
- **Chiến lược CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, tối ưu theo **`f1_macro`**.
- **Tầng 1 (Base Models — 3 họ thuật toán khác bản chất):**
  - `RandomForestClassifier(class_weight='balanced')`
  - `XGBClassifier(objective='multi:softprob', num_class=3)` kết hợp `sample_weight` cân bằng lớp
  - `SVC(probability=True, class_weight='balanced')`
- **Sinh Meta-Features & Khử đa cộng tuyến:**
  - Dùng OOF `predict_proba` trên Train $\to$ ma trận $N \times 9$.
  - Lược bỏ 3 cột xác suất lớp 2 (`*_prob_2`) vì $P(0) + P(1) + P(2) = 1 \to$ còn ma trận **$N \times 6$**.
- **Tầng 2 (Meta-Model):**
  - `LogisticRegression(penalty='l2', solver='lbfgs', class_weight='balanced', max_iter=2000)` chạy `GridSearchCV` cho $C \in [0.001, 0.01, 0.1, 1, 10]$ trực tiếp trên ma trận $N \times 6$.

---

## Kết quả Thực nghiệm (Tập Test — 885 mẫu, Stratified 20%)

| Mô hình | F1-Macro | Recall (Dropout) | Recall (Enrolled) | Recall (Graduate) | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** (Tầng 1) | 0.7018 | 0.7007 | 0.6352 | 0.8009 | 0.7390 |
| **XGBoost** (Tầng 1) | 0.6865 | 0.6937 | 0.6289 | 0.7738 | 0.7220 |
| **SVC** (Tầng 1) | 0.6882 | 0.7183 | 0.4591 | 0.8733 | 0.7492 |
| **Stacking Ensemble (2 tầng, C=1.0)** | **0.6961** | **0.6937** | **0.6667** | **0.7738** | **0.7288** |

> **Nhận xét:**
> - Meta-Model (`LogisticRegression`, `lbfgs`, `class_weight='balanced'`, tối ưu `neg_log_loss` trên ma trận $N \times 6$) chọn $C = 1.0$, giúp **hiệu chỉnh xác suất $P(\text{Dropout})$ chính xác trên toàn dải `4%–95%`** để hiển thị trực tiếp lên biểu đồ Gauge (`< 30%`, `30%–60%`, `≥ 60%`) mà không cần ép khoảng thủ công.
> - Đạt **Recall lớp thiểu số `Enrolled` cao nhất (`66.67%`)** cùng **Precision `Dropout` đạt `83.47%`** và **Precision `Graduate` đạt `86.58%`**.

---

## Hướng dẫn Cài đặt & Chạy Dự án

### 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### 2. Huấn luyện lại toàn bộ Pipeline (tùy chọn)
```bash
python train_pipeline.py
```

### 3. Khởi chạy Ứng dụng Streamlit Dashboard
```bash
streamlit run app.py
```

---

## Công nghệ sử dụng (Tech Stack)
- **Ngôn ngữ:** Python 3.11+
- **Machine Learning:** Scikit-learn, XGBoost, Statsmodels
- **Xử lý & Trực quan hóa dữ liệu:** Pandas, NumPy, Matplotlib, Seaborn, Plotly
- **Triển khai Demo:** Streamlit, Joblib
