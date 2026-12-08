"""
Streamlit Early Warning Dashboard — IT3190 Group 21
Hệ thống Cảnh báo sớm Nguy cơ Thôi học & Kết quả Học tập Sinh viên
(Predict Students' Dropout and Academic Success — 2-Tier Stacking Ensemble)
"""

from __future__ import annotations

import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. CẤU HÌNH TRANG
# ==========================================
st.set_page_config(
    page_title="Student Dropout Early Warning | Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. CSS GIAO DIỆN DASHBOARD
# ==========================================
st.markdown(
    """
<style>
button[kind="primary"] {
    color: #ffffff !important;
    font-weight: 600 !important;
}
button[kind="primary"] div,
button[kind="primary"] p,
button[kind="primary"] span {
    color: #ffffff !important;
    font-weight: 600 !important;
}

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

* { font-family: 'Poppins', sans-serif; line-height: 1.55; box-sizing: border-box; }

h1 { font-size: 1.65rem !important; font-weight: 700 !important; color: #0f172a !important; }
h2 { font-size: 1.05rem !important; font-weight: 600 !important; color: #1e40af !important; }
h3 { font-size: 0.95rem !important; font-weight: 600 !important; color: #1e293b !important; }
p, label { font-size: 0.87rem; color: #475569; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #f1f5f9 !important;
}

.block-container {
    padding: 3.5rem 2.5rem 2.5rem 2.5rem !important;
    max-width: 100% !important;
    width: 100%;
}

.stMetric {
    background: #ffffff !important;
    padding: 1rem 1.25rem !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 8px rgba(0,0,0,0.04) !important;
    border: 1px solid #e2e8f0 !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    font-weight: 700 !important;
    color: #1d4ed8 !important;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.stButton > button,
.stDownloadButton > button {
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    border-radius: 8px !important;
    padding: 0.65rem 1.4rem !important;
    border: none !important;
    background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
    color: white !important;
    box-shadow: 0 2px 8px rgba(29, 78, 216, 0.28) !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.3px;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    box-shadow: 0 4px 14px rgba(29, 78, 216, 0.42) !important;
    transform: translateY(-1px) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 10px !important;
    border: 1px solid #e2e8f0 !important;
    padding: 0.9rem 1rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
    background: #ffffff;
}

.stTabs [data-baseweb="tab-list"] {
    background: #f8fafc;
    border-radius: 8px;
    padding: 4px;
    border: 1px solid #e2e8f0 !important;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 500;
    font-size: 0.84rem;
    color: #64748b !important;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #1d4ed8 !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.09) !important;
    font-weight: 600 !important;
}

[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e8ecf0;
}

.derived-pill {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 0.45rem 0.65rem;
    font-size: 0.78rem;
    color: #334155;
    margin-top: 0.4rem;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 3. ĐƯỜNG DẪN & TẢI MÔ HÌNH ML
# ==========================================
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model_stacking.pkl"
PREPROCESSOR_PATH = APP_DIR / "preprocessor.pkl"
METRICS_PATH = APP_DIR / "models" / "metrics_summary.json"
LOG_FILE = APP_DIR / "prediction_logs.json"

DEFAULT_FEATURES = [
    "Age at enrollment",
    "Gender",
    "Scholarship holder",
    "Tuition fees up to date",
    "Debtor",
    "Admission grade",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (evaluations)",
    "pass_rate_sem1",
    "pass_rate_sem2",
    "grade_trend",
]

CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]


def _load_joblib(path: Path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


@st.cache_resource
def load_model_artifacts() -> dict:
    try:
        missing = [p.name for p in [MODEL_PATH, PREPROCESSOR_PATH] if not p.exists()]
        if missing:
            return {
                "loaded": False,
                "predict_ready": False,
                "error": "Thiếu file mô hình: " + ", ".join(missing) + ". Hãy chạy train_pipeline.py trước.",
            }

        preprocessor = _load_joblib(PREPROCESSOR_PATH)
        bundle = _load_joblib(MODEL_PATH)

        metrics_summary = {}
        if METRICS_PATH.exists():
            metrics_summary = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        return {
            "loaded": True,
            "predict_ready": True,
            "preprocessor": preprocessor,
            "base_models": bundle["base_models"],
            "meta_model": bundle["meta_model"],
            "feature_names": bundle.get("feature_names", DEFAULT_FEATURES),
            "scaled_feature_names": bundle.get("scaled_feature_names"),
            "meta_feature_names": bundle.get("meta_feature_names"),
            "metrics_summary": metrics_summary,
            "error": None,
        }
    except Exception as exc:
        return {
            "loaded": False,
            "predict_ready": False,
            "error": f"Không thể tải mô hình: {exc}",
        }


def compute_derived_features(raw_inputs: dict) -> dict:
    """Tự động tính 3 biến dẫn xuất cốt lõi khớp 100% với tập Train."""
    data = dict(raw_inputs)
    e1 = max(int(data["Curricular units 1st sem (enrolled)"]), 1)
    e2 = max(int(data["Curricular units 2nd sem (enrolled)"]), 1)
    data["pass_rate_sem1"] = float(data["Curricular units 1st sem (approved)"]) / e1
    data["pass_rate_sem2"] = float(data["Curricular units 2nd sem (approved)"]) / e2
    data["grade_trend"] = float(data["Curricular units 2nd sem (grade)"]) - float(
        data["Curricular units 1st sem (grade)"]
    )
    return data


def predict_student_outcome(model_info: dict, full_features: dict) -> dict:
    """Chạy inference qua ColumnTransformer -> 3 Base Models -> Meta-Model (N x 6)."""
    feature_names = model_info["feature_names"]
    input_df = pd.DataFrame([full_features])[feature_names]

    scaled_arr = model_info["preprocessor"].transform(input_df)
    scaled_cols = model_info.get("scaled_feature_names") or list(
        model_info["preprocessor"].get_feature_names_out()
    )
    input_scaled = pd.DataFrame(scaled_arr, columns=scaled_cols)

    meta_cols = {}
    base_model_probs = {}
    for name, est in model_info["base_models"]:
        proba = est.predict_proba(input_scaled)[0]
        base_model_probs[name] = {
            "Dropout": float(proba[0]),
            "Enrolled": float(proba[1]),
            "Graduate": float(proba[2]),
        }
        # Bỏ prob_2 để khớp ma trận N x 6 khử đa cộng tuyến
        meta_cols[f"{name}_prob_0"] = [float(proba[0])]
        meta_cols[f"{name}_prob_1"] = [float(proba[1])]

    meta_df = pd.DataFrame(meta_cols)
    expected_meta_cols = model_info.get("meta_feature_names") or list(meta_df.columns)
    meta_input = meta_df[expected_meta_cols]

    meta_model = model_info["meta_model"]
    final_probs = meta_model.predict_proba(meta_input)[0]
    pred_class = int(meta_model.predict(meta_input)[0])

    return {
        "pred_class": pred_class,
        "pred_label": CLASS_NAMES[pred_class],
        "probs": {
            "Dropout": float(final_probs[0]),
            "Enrolled": float(final_probs[1]),
            "Graduate": float(final_probs[2]),
        },
        "dropout_risk_pct": float(final_probs[0] * 100.0),
        "base_model_probs": base_model_probs,
    }


# ==========================================
# 4. HÀM BIỂU ĐỒ & ĐÁNH GIÁ RỦI RO
# ==========================================
def get_risk_tier(dropout_pct: float) -> tuple[str, str, str]:
    """Phân ngưỡng cảnh báo trực tiếp theo P(Dropout) * 100%."""
    if dropout_pct < 30.0:
        return "An toàn (Graduate)", "#10B981", "low"
    if dropout_pct < 60.0:
        return "Cần theo dõi (Enrolled / Cảnh báo sớm)", "#F59E0B", "medium"
    return "Nguy cơ thôi học cao (Dropout Risk)", "#EF4444", "high"


def draw_dropout_gauge(dropout_pct: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=dropout_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "color": "#0f172a"}},
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Xác suất Rủi ro Thôi học P(Dropout)", "font": {"size": 14, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#334155"},
                "bar": {"color": "rgba(15, 23, 42, 0.15)", "thickness": 0.2},
                "bgcolor": "#ffffff",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "#10B981"},
                    {"range": [30, 60], "color": "#F59E0B"},
                    {"range": [60, 100], "color": "#EF4444"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 4},
                    "thickness": 0.8,
                    "value": dropout_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=20, r=20, t=42, b=10),
        font={"family": "Poppins, Arial, sans-serif", "color": "#0f172a"},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def draw_class_probability_bar(probs: dict) -> go.Figure:
    labels = ["Dropout (Thôi học)", "Enrolled (Đang học / Chậm)", "Graduate (Tốt nghiệp)"]
    values = [probs["Dropout"] * 100, probs["Enrolled"] * 100, probs["Graduate"] * 100]
    colors = ["#EF4444", "#F59E0B", "#10B981"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(size=12, color="#0f172a"),
        )
    )
    fig.update_layout(
        height=190,
        margin=dict(l=10, r=45, t=12, b=10),
        xaxis=dict(range=[0, 112], showgrid=True, gridcolor="#e2e8f0", ticksuffix="%"),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Poppins, Arial, sans-serif", "size": 11, "color": "#1e293b"},
    )
    return fig


def build_risk_signals_table(features: dict) -> pd.DataFrame:
    tuition_ok = int(features["Tuition fees up to date"]) == 1
    is_debtor = int(features["Debtor"]) == 1
    pr1 = features["pass_rate_sem1"]
    pr2 = features["pass_rate_sem2"]
    g_trend = features["grade_trend"]
    g2 = features["Curricular units 2nd sem (grade)"]

    rows = [
        {
            "Tín hiệu": "Tình trạng học phí",
            "Giá trị": "Đúng hạn" if tuition_ok else "Chưa đóng / Trễ hạn",
            "Đánh giá": "✅ Bình thường" if tuition_ok else "🔴 Rủi ro rất cao",
        },
        {
            "Tín hiệu": "Tình trạng công nợ (Debtor)",
            "Giá trị": "Đang nợ" if is_debtor else "Không nợ",
            "Đánh giá": "🔴 Cần hỗ trợ tài chính" if is_debtor else "✅ An toàn",
        },
        {
            "Tín hiệu": "Tỷ lệ qua môn Học kỳ 1",
            "Giá trị": f"{pr1 * 100:.1f}%",
            "Đánh giá": "✅ Tốt" if pr1 >= 0.75 else ("⚠️ Trung bình" if pr1 >= 0.5 else "🔴 Dưới 50% (Rủi ro cao)"),
        },
        {
            "Tín hiệu": "Tỷ lệ qua môn Học kỳ 2",
            "Giá trị": f"{pr2 * 100:.1f}%",
            "Đánh giá": "✅ Tốt" if pr2 >= 0.75 else ("⚠️ Trung bình" if pr2 >= 0.5 else "🔴 Dưới 50% (Rủi ro cao)"),
        },
        {
            "Tín hiệu": "Xu hướng điểm (K2 - K1)",
            "Giá trị": f"{g_trend:+.2f} (thang 20)",
            "Đánh giá": "🔴 Giảm mạnh" if g_trend <= -2.0 else ("⚠️ Giảm nhẹ" if g_trend < 0 else "✅ Ổn định / Cải thiện"),
        },
        {
            "Tín hiệu": "Điểm TB Học kỳ 2 (thang 20)",
            "Giá trị": f"{g2:.2f} / 20",
            "Đánh giá": "✅ Đạt chuẩn" if g2 >= 12.0 else ("⚠️ Sát ngưỡng" if g2 >= 10.0 else "🔴 Chưa đạt / 0 điểm"),
        },
    ]
    return pd.DataFrame(rows)


# ==========================================
# 5. QUẢN LÝ LỊCH SỬ DỰ BÁO (JSON)
# ==========================================
def load_prediction_logs() -> list[dict]:
    if LOG_FILE.exists():
        try:
            return json.loads(LOG_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_prediction_log(entry: dict) -> None:
    logs = load_prediction_logs()
    logs.append(entry)
    LOG_FILE.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")


def draw_student_trend_chart(student_df: pd.DataFrame):
    if len(student_df) == 0:
        return None
    df_plot = student_df.copy()
    df_plot["timestamp"] = pd.to_datetime(df_plot["timestamp"])
    df_plot = df_plot.sort_values("timestamp")

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(
        df_plot["timestamp"],
        df_plot["dropout_risk_pct"],
        marker="o",
        linestyle="-",
        color="#EF4444",
        linewidth=2.2,
        markersize=7,
        label="P(Dropout) %",
    )
    ax.axhspan(0, 30, color="#10B981", alpha=0.08)
    ax.axhspan(30, 60, color="#F59E0B", alpha=0.08)
    ax.axhspan(60, 100, color="#EF4444", alpha=0.08)
    ax.axhline(60, color="#EF4444", linestyle="--", linewidth=1, alpha=0.7)
    ax.axhline(30, color="#F59E0B", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_ylim(0, 105)
    ax.set_title("Diễn biến Xác suất Rủi ro Thôi học theo Thời gian", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Thời điểm đánh giá")
    ax.set_ylabel("Nguy cơ thôi học (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(rotation=30)
    fig.tight_layout()
    plt.close(fig)
    return fig


# ==========================================
# 6. KHỞI TẠO MODEL & SIDEBAR
# ==========================================
model_info = load_model_artifacts()
model_ready = bool(model_info.get("predict_ready"))
metrics_summary = model_info.get("metrics_summary", {})
stack_test_metrics = metrics_summary.get("stacking", {}).get("test", {})

with st.sidebar:
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #1e3a8a, #1d4ed8);
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.4rem;
        ">
            <div style="color:white; font-weight:700; font-size:0.98rem;">
                🎓 AI Early Warning System
            </div>
            <div style="color:rgba(255,255,255,0.78); font-size:0.74rem; margin-top:2px;">
                IT3190 ML &bull; Group 21 (HUST)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("👤 Thông tin Sinh viên")
    student_name = st.text_input("Họ và tên", value="Nguyễn Văn A")
    student_id = st.text_input("Mã số sinh viên (MSSV)", value="20230001")
    student_class = st.text_input("Lớp / Chương trình", value="IT1 - K68")

    st.markdown("---")
    st.subheader("⚖️ Quy đổi Thang điểm")
    grade_scale = st.selectbox(
        "Thang điểm nhập cho HK1 & HK2",
        ["Thang 20 (chuẩn UCI)", "Thang 10 (Việt Nam)", "Thang 4.0 (GPA HUST)"],
        index=0,
        help="Hệ thống tự động quy đổi sang thang 0–20 khớp 100% với dữ liệu huấn luyện.",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="
            background:#f8fafc; border-radius:8px;
            padding:0.7rem; border:1px solid #e2e8f0;
        ">
            <div style="font-size:0.68rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:0.35rem;">
                THÔNG TIN MÔ HÌNH
            </div>
            <div style="font-size:0.78rem; color:#334155;">
                • Kiến trúc: Stacking 2 tầng<br>
                • Tầng 1: RF + XGBoost + SVC<br>
                • Tầng 2: LogisticRegression (L2)<br>
                • Đặc trưng: 14 gốc + 3 dẫn xuất<br>
                • Dataset: UCI #697 (4.424 mẫu)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# 7. HEADER & KPI CARDS
# ==========================================
status_badge = "🟢 Mô hình Online" if model_ready else "🔴 Chưa có Model"
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 62%, #0891b2 100%);
        border-radius: 10px;
        padding: 1.05rem 1.5rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    ">
        <div>
            <div style="color:white; font-size:1.18rem; font-weight:700; letter-spacing:-0.3px;">
                🎓 Hệ thống Cảnh báo sớm Nguy cơ Thôi học & Kết quả Học tập Sinh viên
            </div>
            <div style="color:rgba(255,255,255,0.78); font-size:0.8rem; margin-top:0.15rem;">
                Dashboard hỗ trợ Cố vấn học tập &bull; Dự báo đa lớp (Dropout / Enrolled / Graduate) bằng Stacking Ensemble
            </div>
        </div>
        <div style="
            background:rgba(255,255,255,0.16); color:white;
            font-size:0.75rem; padding:0.35rem 0.9rem;
            border-radius:20px; font-weight:600; white-space:nowrap;
        ">
            {status_badge}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

f1_macro_val = stack_test_metrics.get("f1_macro")
recall_drop_val = stack_test_metrics.get("recall_dropout")
acc_val = stack_test_metrics.get("accuracy")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Trạng thái", "🟢 Ready" if model_ready else "⚠️ Offline")
k2.metric("F1-Macro (Test)", f"{f1_macro_val * 100:.1f}%" if f1_macro_val is not None else "—")
k3.metric("Recall Dropout (Test)", f"{recall_drop_val * 100:.1f}%" if recall_drop_val is not None else "—")
k4.metric("Accuracy (Test)", f"{acc_val * 100:.1f}%" if acc_val is not None else "—")

if not model_ready:
    st.error(model_info.get("error", "Mô hình chưa sẵn sàng."))

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 8. KHU VỰC NHẬP LIỆU (3 THẺ NGANG) & KẾT QUẢ
# ==========================================
col_input, col_output = st.columns([6.2, 3.8], gap="large")

scale_max = 20.0 if "20" in grade_scale else (10.0 if "10" in grade_scale else 4.0)
scale_factor = 20.0 / scale_max
default_g1 = round(12.5 / scale_factor, 2)
default_g2 = round(12.0 / scale_factor, 2)

with col_input:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.75rem;">
            <div style="width:4px; height:20px; background:linear-gradient(180deg,#1d4ed8,#0891b2); border-radius:2px;"></div>
            <span style="font-size:0.95rem; font-weight:600; color:#1e293b;">
                Nhập hồ sơ & Kết quả học tập (14 biến đầu vào &bull; 3 biến dẫn xuất tự động tính)
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="small")

    with c1:
        with st.container(border=True):
            st.markdown("**1. Hồ sơ & Tài chính**")
            age_enroll = st.number_input("Tuổi khi nhập học", min_value=17, max_value=60, value=20, step=1)
            gender_label = st.selectbox("Giới tính", ["Nữ (0)", "Nam (1)"], index=1)
            gender = 1 if "Nam" in gender_label else 0
            admission_grade = st.slider("Điểm đầu vào (0–200)", min_value=95.0, max_value=200.0, value=127.0, step=0.5)
            tuition_up_to_date = int(st.toggle("Đóng học phí đúng hạn", value=True))
            scholarship_holder = int(st.toggle("Đang nhận học bổng", value=False))
            debtor = int(st.toggle("Đang nợ học phí (Debtor)", value=False))

    with c2:
        with st.container(border=True):
            st.markdown("**2. Kết quả Học kỳ 1**")
            enrolled_1st = st.number_input("Tín chỉ / HP đăng ký (K1)", min_value=0, max_value=26, value=6, step=1)
            approved_1st = st.number_input(
                "Tín chỉ / HP đạt (K1)",
                min_value=0,
                max_value=max(26, int(enrolled_1st)),
                value=min(5, int(enrolled_1st)),
                step=1,
            )
            eval_1st = st.number_input("Số lần đánh giá / thi (K1)", min_value=0, max_value=45, value=7, step=1)
            grade_1st_input = st.slider(
                f"Điểm TB Kỳ 1 (0–{scale_max:g})",
                min_value=0.0,
                max_value=float(scale_max),
                value=float(default_g1),
                step=0.1,
            )
            grade_1st = float(grade_1st_input * scale_factor)
            pr1_preview = approved_1st / max(enrolled_1st, 1)
            st.markdown(
                f'<div class="derived-pill">📊 <b>Tỷ lệ qua môn K1:</b> {pr1_preview * 100:.1f}%<br>🎯 <b>Quy đổi thang 20:</b> {grade_1st:.2f}/20</div>',
                unsafe_allow_html=True,
            )

    with c3:
        with st.container(border=True):
            st.markdown("**3. Kết quả Học kỳ 2**")
            enrolled_2nd = st.number_input("Tín chỉ / HP đăng ký (K2)", min_value=0, max_value=26, value=6, step=1)
            approved_2nd = st.number_input(
                "Tín chỉ / HP đạt (K2)",
                min_value=0,
                max_value=max(26, int(enrolled_2nd)),
                value=min(5, int(enrolled_2nd)),
                step=1,
            )
            eval_2nd = st.number_input("Số lần đánh giá / thi (K2)", min_value=0, max_value=45, value=7, step=1)
            grade_2nd_input = st.slider(
                f"Điểm TB Kỳ 2 (0–{scale_max:g})",
                min_value=0.0,
                max_value=float(scale_max),
                value=float(default_g2),
                step=0.1,
            )
            grade_2nd = float(grade_2nd_input * scale_factor)
            pr2_preview = approved_2nd / max(enrolled_2nd, 1)
            trend_preview = grade_2nd - grade_1st
            st.markdown(
                f'<div class="derived-pill">📊 <b>Tỷ lệ qua môn K2:</b> {pr2_preview * 100:.1f}%<br>📈 <b>Xu hướng điểm (K2-K1):</b> {trend_preview:+.2f}</div>',
                unsafe_allow_html=True,
            )

    btn_predict = st.button("🔍 PHÂN TÍCH NGUY CƠ THÔI HỌC", use_container_width=True, type="primary")

with col_output:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.75rem;">
            <div style="width:4px; height:20px; background:linear-gradient(180deg,#0891b2,#06b6d4); border-radius:2px;"></div>
            <span style="font-size:0.95rem; font-weight:600; color:#1e293b;">
                Kết quả Cảnh báo sớm
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if btn_predict:
        if not model_ready:
            st.error("Mô hình chưa sẵn sàng. Hãy chạy `python train_pipeline.py` trước.")
            st.stop()

        raw_inputs = {
            "Age at enrollment": int(age_enroll),
            "Gender": int(gender),
            "Scholarship holder": int(scholarship_holder),
            "Tuition fees up to date": int(tuition_up_to_date),
            "Debtor": int(debtor),
            "Admission grade": float(admission_grade),
            "Curricular units 1st sem (enrolled)": int(enrolled_1st),
            "Curricular units 1st sem (approved)": int(approved_1st),
            "Curricular units 1st sem (grade)": float(grade_1st),
            "Curricular units 1st sem (evaluations)": int(eval_1st),
            "Curricular units 2nd sem (enrolled)": int(enrolled_2nd),
            "Curricular units 2nd sem (approved)": int(approved_2nd),
            "Curricular units 2nd sem (grade)": float(grade_2nd),
            "Curricular units 2nd sem (evaluations)": int(eval_2nd),
        }
        full_features = compute_derived_features(raw_inputs)

        with st.spinner("Đang chạy Stacking Ensemble 2 tầng..."):
            result = predict_student_outcome(model_info, full_features)

        dropout_pct = result["dropout_risk_pct"]
        tier_label, tier_color, tier_code = get_risk_tier(dropout_pct)
        st.toast(f"Phân tích xong: {tier_label} ({dropout_pct:.1f}%)", icon="✅")

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "student_id": student_id,
            "student_name": student_name,
            "student_class": student_class,
            "predicted_class": result["pred_label"],
            "risk_tier": tier_label,
            "dropout_risk_pct": round(dropout_pct, 2),
            "prob_dropout": round(result["probs"]["Dropout"], 4),
            "prob_enrolled": round(result["probs"]["Enrolled"], 4),
            "prob_graduate": round(result["probs"]["Graduate"], 4),
            **full_features,
        }
        save_prediction_log(log_entry)

        with st.container(border=True):
            st.plotly_chart(
                draw_dropout_gauge(dropout_pct),
                use_container_width=True,
                config={"responsive": True, "displayModeBar": False},
            )
            st.markdown(
                f"""
                <div style="text-align:center; margin-top:-8px; margin-bottom:10px;">
                    <span style="background:{tier_color}; color:white; padding:7px 20px; border-radius:20px; font-weight:700; font-size:0.9rem;">
                        {tier_label}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Phân phối xác suất 3 lớp (Stacking Meta-Model):**")
            st.plotly_chart(
                draw_class_probability_bar(result["probs"]),
                use_container_width=True,
                config={"responsive": True, "displayModeBar": False},
            )

        if tier_code == "low":
            st.success(
                "Sinh viên có tiến độ học tập tích cực và nguy cơ thôi học thấp. Tiếp tục duy trì nhịp độ học tập hiện tại."
            )
        elif tier_code == "medium":
            st.warning(
                "Cảnh báo sớm: Sinh viên có dấu hiệu chậm tiến độ hoặc rủi ro tiềm ẩn. Cố vấn học tập nên trao đổi định kỳ và rà soát kế hoạch học phần."
            )
        else:
            st.error(
                "CẢNH BÁO NGUY CƠ THÔI HỌC CAO: Cần liên hệ trực tiếp sinh viên để kiểm tra vướng mắc học phí, khối lượng tín chỉ và phương án hỗ trợ học vụ."
            )

        with st.expander("🔎 Bảng phân tích tín hiệu rủi ro & Chi tiết Base Models", expanded=True):
            st.dataframe(
                build_risk_signals_table(full_features),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("**Xác suất từ từng Base Model (Tầng 1):**")
            bm_df = pd.DataFrame(result["base_model_probs"]).T * 100
            bm_df.index.name = "Base Model"
            st.dataframe(bm_df.round(1).astype(str) + "%", use_container_width=True)
    else:
        st.markdown(
            """
            <div style="
                background:#f8fafc;
                border: 2px dashed #cbd5e1;
                border-radius: 10px;
                padding: 3rem 1.5rem;
                text-align: center;
                margin-top: 0.4rem;
            ">
                <div style="font-size:2.2rem; margin-bottom:0.6rem;">📊</div>
                <div style="font-size:0.92rem; font-weight:600; color:#1e293b; margin-bottom:0.35rem;">
                    Chưa có kết quả phân tích
                </div>
                <div style="font-size:0.8rem; color:#64748b;">
                    Điền thông tin ở 3 thẻ bên trái và nhấn<br>
                    <strong>PHÂN TÍCH NGUY CƠ THÔI HỌC</strong> để xem biểu đồ Gauge & phân tích rủi ro.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==========================================
# 9. TRUNG TÂM DỮ LIỆU, LỊCH SỬ & BÁO CÁO CỐ VẤN HỌC TẬP
# ==========================================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.75rem;">
        <div style="width:4px; height:22px; background:linear-gradient(180deg,#7c3aed,#1d4ed8); border-radius:2px;"></div>
        <span style="font-size:1rem; font-weight:700; color:#0f172a;">
            Quản lý Lịch sử Dự báo & Báo cáo Cố vấn học tập
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

all_logs = load_prediction_logs()

tab_history, tab_analytics, tab_export = st.tabs(
    ["📋 Lịch sử dự báo", "📈 Xu hướng & Diễn giải Mô hình", "📤 Xuất báo cáo (CSV / JSON)"]
)

with tab_history:
    if len(all_logs) > 0:
        logs_df = pd.DataFrame(all_logs)
        logs_df["time_str"] = pd.to_datetime(logs_df["timestamp"]).dt.strftime("%d/%m/%Y %H:%M")

        unique_students = logs_df["student_name"].dropna().unique().tolist()
        selected_student = st.selectbox("Lọc theo sinh viên", ["Tất cả"] + unique_students)
        view_df = logs_df if selected_student == "Tất cả" else logs_df[logs_df["student_name"] == selected_student]

        display_cols = [
            c
            for c in [
                "time_str",
                "student_id",
                "student_name",
                "risk_tier",
                "dropout_risk_pct",
                "pass_rate_sem1",
                "pass_rate_sem2",
                "grade_trend",
                "Tuition fees up to date",
            ]
            if c in view_df.columns
        ]

        st.dataframe(
            view_df[display_cols].iloc[::-1],
            use_container_width=True,
            hide_index=True,
            column_config={
                "time_str": st.column_config.TextColumn("Thời gian"),
                "student_id": st.column_config.TextColumn("MSSV"),
                "student_name": st.column_config.TextColumn("Sinh viên"),
                "risk_tier": st.column_config.TextColumn("Mức cảnh báo"),
                "dropout_risk_pct": st.column_config.ProgressColumn(
                    "Nguy cơ thôi học (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "pass_rate_sem1": st.column_config.NumberColumn("Qua môn K1", format="%.2f"),
                "pass_rate_sem2": st.column_config.NumberColumn("Qua môn K2", format="%.2f"),
                "grade_trend": st.column_config.NumberColumn("Xu hướng điểm", format="%+.2f"),
                "Tuition fees up to date": st.column_config.NumberColumn("Học phí đúng hạn"),
            },
        )

        csv_bytes = view_df.drop(columns=["time_str"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Tải danh sách lọc (CSV)",
            data=csv_bytes,
            file_name="student_dropout_history.csv",
            mime="text/csv",
            type="primary",
        )
    else:
        st.info("Chưa có lịch sử dự báo nào. Hãy thực hiện phân tích ở phía trên để ghi nhận vào `prediction_logs.json`.")

with tab_analytics:
    col_a1, col_a2 = st.columns([1.2, 1], gap="large")

    with col_a1:
        st.markdown("**Biểu đồ xu hướng rủi ro của từng sinh viên**")
        if len(all_logs) > 0:
            logs_raw_df = pd.DataFrame(all_logs)
            stu_choice = st.selectbox(
                "Chọn sinh viên để theo dõi",
                logs_raw_df["student_name"].dropna().unique().tolist(),
                key="trend_student_select",
            )
            stu_logs = logs_raw_df[logs_raw_df["student_name"] == stu_choice]
            fig_trend = draw_student_trend_chart(stu_logs)
            if fig_trend is not None:
                st.pyplot(fig_trend)

            s1, s2, s3 = st.columns(3)
            s1.metric("Nguy cơ gần nhất", f"{stu_logs.iloc[-1]['dropout_risk_pct']:.1f}%")
            s2.metric("Nguy cơ cao nhất", f"{stu_logs['dropout_risk_pct'].max():.1f}%")
            s3.metric("Số lần đánh giá", len(stu_logs))

            if len(stu_logs) >= 3:
                last3 = stu_logs.tail(3)["dropout_risk_pct"].values
                if last3[0] < last3[1] < last3[2]:
                    st.error("⚠️ CẢNH BÁO: Nguy cơ thôi học tăng liên tiếp qua 3 lần đánh giá gần nhất!")
        else:
            st.info("Chưa có log lịch sử để vẽ xu hướng.")

    with col_a2:
        st.markdown("**Trọng số Meta-Model (`meta_model.coef_`) & Hiệu năng Test**")
        meta_coef = metrics_summary.get("meta_coef")
        if meta_coef:
            coef_df = pd.DataFrame(meta_coef).T
            st.dataframe(coef_df.round(3), use_container_width=True)
            st.caption("Trọng số càng lớn (dương) cho thấy xác suất của Base Model đó đóng góp càng mạnh vào lớp tương ứng.")

        base_m = metrics_summary.get("base_models", {})
        if base_m and stack_test_metrics:
            comp_rows = []
            for m_name, m_data in base_m.items():
                t = m_data["test"]
                comp_rows.append(
                    {
                        "Mô hình": m_name,
                        "F1-Macro": round(t["f1_macro"], 4),
                        "Recall Dropout": round(t["recall_dropout"], 4),
                        "Accuracy": round(t["accuracy"], 4),
                    }
                )
            comp_rows.append(
                {
                    "Mô hình": "Stacking Ensemble",
                    "F1-Macro": round(stack_test_metrics["f1_macro"], 4),
                    "Recall Dropout": round(stack_test_metrics["recall_dropout"], 4),
                    "Accuracy": round(stack_test_metrics["accuracy"], 4),
                }
            )
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

with tab_export:
    st.markdown("**Xuất Báo cáo Toàn bộ cho Cố vấn học tập**")
    if len(all_logs) > 0:
        exp_df = pd.DataFrame(all_logs)
        high_risk_cnt = int((exp_df["dropout_risk_pct"] >= 60.0).sum())

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Tổng lượt dự báo", len(exp_df))
        e2.metric("Số sinh viên", exp_df["student_name"].nunique())
        e3.metric("Nguy cơ cao (≥60%)", high_risk_cnt)
        e4.metric("Nguy cơ TB toàn hệ thống", f"{exp_df['dropout_risk_pct'].mean():.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="⬇️ Xuất toàn bộ CSV",
                data=exp_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="all_student_predictions.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="⬇️ Xuất toàn bộ JSON (prediction_logs.json)",
                data=json.dumps(all_logs, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="prediction_logs.json",
                mime="application/json",
                type="primary",
                use_container_width=True,
            )
    else:
        st.info("Chưa có dữ liệu dự báo để xuất báo cáo.")
