"""
EduPredict AI — Student Performance Prediction System
======================================================
Main Streamlit application providing a premium SaaS-style dashboard
for predicting student exam scores using machine learning.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os
import sys
from datetime import datetime

# ── Add project root to path ────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, FEATURE_RANGES, load_dataset
from src.prediction import (
    predict_score, validate_inputs, get_performance_band,
    format_prediction_report, get_sample_students, load_scaler
)

# ── Paths ────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(PROJECT_DIR, "data", "student_performance.csv")
BEST_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "best_model.joblib")
SCALER_PATH = os.path.join(PROJECT_DIR, "models", "scaler.joblib")
EVAL_RESULTS_PATH = os.path.join(PROJECT_DIR, "models", "evaluation_results.json")
CSS_PATH = os.path.join(PROJECT_DIR, "assets", "custom.css")


# ══════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="EduPredict AI — Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "EduPredict AI — Understand Performance. Predict Potential."
    },
)


# ══════════════════════════════════════════════════════════════════════════
# CSS & THEMING
# ══════════════════════════════════════════════════════════════════════════
def load_css():
    """Load custom CSS from the assets directory."""
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ── Plotly theme for consistent dark charts ──────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17, 22, 56, 0.4)",
    font=dict(family="Inter, sans-serif", color="#c5cae9", size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(gridcolor="rgba(79, 172, 254, 0.06)", zerolinecolor="rgba(79, 172, 254, 0.1)"),
    yaxis=dict(gridcolor="rgba(79, 172, 254, 0.06)", zerolinecolor="rgba(79, 172, 254, 0.1)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(79, 172, 254, 0.1)", borderwidth=1),
    colorway=["#4facfe", "#7c5cfc", "#00f2fe", "#10b981", "#f59e0b", "#ef4444", "#e879f9"],
)


# ══════════════════════════════════════════════════════════════════════════
# DATA & MODEL LOADING (CACHED)
# ══════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    """Load the student performance dataset (cached)."""
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    """Load the trained model (cached as a resource)."""
    if not os.path.exists(BEST_MODEL_PATH):
        return None
    return joblib.load(BEST_MODEL_PATH)


@st.cache_resource
def load_scaler_cached():
    """Load the fitted scaler (cached as a resource)."""
    if not os.path.exists(SCALER_PATH):
        return None
    return joblib.load(SCALER_PATH)


@st.cache_data
def load_eval_results():
    """Load evaluation results JSON (cached)."""
    if not os.path.exists(EVAL_RESULTS_PATH):
        return None
    with open(EVAL_RESULTS_PATH, "r") as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════
def create_gauge_svg(score, color, size=200):
    """Create an SVG circular gauge for score display."""
    radius = 80
    circumference = 2 * 3.14159 * radius
    offset = circumference - (score / 100) * circumference

    svg = f"""
    <svg width="{size}" height="{size}" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
        <circle cx="100" cy="100" r="{radius}" fill="none"
                stroke="rgba(79, 172, 254, 0.08)" stroke-width="14"/>
        <circle cx="100" cy="100" r="{radius}" fill="none"
                stroke="{color}" stroke-width="14"
                stroke-dasharray="{circumference}"
                stroke-dashoffset="{offset}"
                stroke-linecap="round"
                transform="rotate(-90, 100, 100)"
                style="transition: stroke-dashoffset 1s ease;"/>
        <text x="100" y="90" text-anchor="middle" fill="#ffffff"
              font-family="Inter, sans-serif" font-size="38" font-weight="800">
            {score}
        </text>
        <text x="100" y="118" text-anchor="middle" fill="#8b95b8"
              font-family="Inter, sans-serif" font-size="14" font-weight="500">
            out of 100
        </text>
    </svg>
    """
    return svg


def show_footer():
    """Display the application footer."""
    st.markdown(
        """
        <div class="app-footer">
            <strong>EduPredict AI</strong> &nbsp;·&nbsp; Understand Performance. Predict Potential.<br>
            Built with Machine Learning &nbsp;·&nbsp; Streamlit + Scikit-learn
        </div>
        """,
        unsafe_allow_html=True,
    )


def check_prerequisites():
    """Check if all required files exist. Returns list of missing items."""
    missing = []
    if not os.path.exists(DATA_PATH):
        missing.append("Dataset (data/student_performance.csv)")
    if not os.path.exists(BEST_MODEL_PATH):
        missing.append("Trained model (models/best_model.joblib)")
    if not os.path.exists(SCALER_PATH):
        missing.append("Scaler (models/scaler.joblib)")
    if not os.path.exists(EVAL_RESULTS_PATH):
        missing.append("Evaluation results (models/evaluation_results.json)")
    return missing


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
def render_sidebar():
    """Render the sidebar with navigation and branding."""
    with st.sidebar:
        # ── Logo & Branding ──────────────────────────────────────────────
        st.markdown(
            """
            <div class="logo-area">
                <div style="font-size: 2.5rem; margin-bottom: 0.2rem;">🎓</div>
                <h2>EduPredict AI</h2>
                <p>Understand Performance. Predict Potential.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")  # spacer

        # ── Navigation ───────────────────────────────────────────────────
        page = st.radio(
            "Navigation",
            options=[
                "📊 Dashboard",
                "🎯 Predict Score",
                "🔬 Model Insights",
                "📋 Dataset Explorer",
                "ℹ️ About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # ── Sidebar Info ─────────────────────────────────────────────────
        missing = check_prerequisites()
        if missing:
            st.warning(
                "**Setup needed:**\n"
                "Run `python train_model.py` to generate the dataset and train the model.",
                icon="⚠️",
            )
        else:
            st.success("All systems ready", icon="✅")

        return page


# ══════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════
def page_dashboard():
    """Render the main dashboard page."""
    df = load_data()
    eval_results = load_eval_results()

    # ── Welcome Banner ───────────────────────────────────────────────────
    st.markdown(
        """
        <div class="welcome-banner">
            <h1>Student Performance Dashboard</h1>
            <p>
                Explore student data, understand key performance patterns, and predict
                exam scores using machine learning. This system analyzes academic and
                lifestyle factors to provide score estimates.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Action Buttons ───────────────────────────────────────────────────
    col_btn1, col_btn2, _ = st.columns([1, 1, 2])
    with col_btn1:
        if st.button("🎯 Predict Student Score", use_container_width=True):
            st.session_state["nav_page"] = "🎯 Predict Score"
            st.rerun()
    with col_btn2:
        if st.button("🔬 Explore Model Insights", use_container_width=True):
            st.session_state["nav_page"] = "🔬 Model Insights"
            st.rerun()

    if df is None or eval_results is None:
        st.info(
            "📂 **Dataset and model not found.** Run `python train_model.py` first to generate "
            "the dataset and train the ML models.",
            icon="ℹ️",
        )
        show_footer()
        return

    st.markdown("")  # spacer

    # ── Summary Metric Cards ─────────────────────────────────────────────
    best_model_name = eval_results.get("best_model", "N/A")
    best_r2 = eval_results["models"].get(best_model_name, {}).get("R2", 0)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Students", f"{len(df):,}")
    with col2:
        st.metric("Avg Final Score", f"{df[TARGET_COLUMN].mean():.1f}")
    with col3:
        st.metric("Best Model", best_model_name)
    with col4:
        st.metric("Model R² Score", f"{best_r2:.4f}")

    st.markdown("")

    # ── Charts Section ───────────────────────────────────────────────────
    st.markdown("## 📈 Data Visualizations")

    # Row 1: Score Distribution + Study Hours vs Score
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig = px.histogram(
            df, x=TARGET_COLUMN, nbins=30,
            title="Distribution of Final Exam Scores",
            labels={TARGET_COLUMN: "Final Score"},
            color_discrete_sequence=["#4facfe"],
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        fig.update_traces(marker_line_color="rgba(79, 172, 254, 0.4)", marker_line_width=1)
        st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        fig = px.scatter(
            df, x="Study_Hours_Per_Day", y=TARGET_COLUMN,
            title="Study Hours vs Final Score",
            labels={"Study_Hours_Per_Day": "Study Hours / Day", TARGET_COLUMN: "Final Score"},
            color_discrete_sequence=["#7c5cfc"],
            opacity=0.6,
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    # Row 2: Attendance vs Score + Internal Marks vs Score
    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        fig = px.scatter(
            df, x="Attendance_Percent", y=TARGET_COLUMN,
            title="Attendance vs Final Score",
            labels={"Attendance_Percent": "Attendance (%)", TARGET_COLUMN: "Final Score"},
            color_discrete_sequence=["#00f2fe"],
            opacity=0.6,
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with chart_col4:
        fig = px.scatter(
            df, x="Internal_Marks", y=TARGET_COLUMN,
            title="Internal Marks vs Final Score",
            labels={"Internal_Marks": "Internal Marks", TARGET_COLUMN: "Final Score"},
            color_discrete_sequence=["#10b981"],
            opacity=0.6,
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    # Row 3: Correlation Heatmap + Model Comparison
    chart_col5, chart_col6 = st.columns(2)

    with chart_col5:
        numeric_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        corr = df[numeric_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            title="Feature Correlation Heatmap",
            color_continuous_scale=["#0a0e27", "#4facfe", "#7c5cfc"],
            aspect="auto",
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    with chart_col6:
        # Model comparison chart
        model_names = list(eval_results["models"].keys())
        metrics_to_show = ["MAE", "RMSE", "R2"]

        comparison_data = []
        for name in model_names:
            for metric in metrics_to_show:
                comparison_data.append({
                    "Model": name,
                    "Metric": metric,
                    "Value": eval_results["models"][name][metric],
                })

        comp_df = pd.DataFrame(comparison_data)
        fig = px.bar(
            comp_df, x="Model", y="Value", color="Metric",
            barmode="group",
            title="Model Evaluation Comparison",
            color_discrete_sequence=["#4facfe", "#7c5cfc", "#10b981"],
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    show_footer()


# ══════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT SCORE
# ══════════════════════════════════════════════════════════════════════════
def page_predict_score():
    """Render the prediction form and results page."""
    model = load_model()
    scaler = load_scaler_cached()

    st.markdown("# 🎯 Predict Student Score")
    st.markdown(
        '<div class="info-banner">'
        "Enter a student's academic and lifestyle information below to get a predicted "
        "final exam score. The prediction is an estimate based on the trained ML model."
        "</div>",
        unsafe_allow_html=True,
    )

    if model is None or scaler is None:
        st.error(
            "**Model not found.** Please run `python train_model.py` to train the model before making predictions.",
            icon="🚫",
        )
        show_footer()
        return

    # ── Initialize session state for inputs ──────────────────────────────
    defaults = {
        "study_hours": 5.0,
        "attendance": 75.0,
        "internal_marks": 65.0,
        "previous_score": 60.0,
        "assignment_score": 68.0,
        "class_participation": 6.0,
        "sleep_hours": 7.0,
    }

    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # ── Control Buttons Row ──────────────────────────────────────────────
    btn_col1, btn_col2, btn_col3, _ = st.columns([1, 1, 1, 1])

    with btn_col1:
        predict_clicked = st.button("🎯 Predict Score", use_container_width=True, type="primary")
    with btn_col2:
        if st.button("🔄 Reset Inputs", use_container_width=True):
            for key, val in defaults.items():
                st.session_state[key] = val
            if "prediction_result" in st.session_state:
                del st.session_state["prediction_result"]
            st.rerun()
    with btn_col3:
        sample_students = get_sample_students()
        sample_labels = [s["label"] for s in sample_students]
        selected_sample = st.selectbox(
            "Load Sample", options=["-- Select --"] + sample_labels,
            label_visibility="collapsed",
        )
        if selected_sample != "-- Select --":
            sample = next(s for s in sample_students if s["label"] == selected_sample)
            st.session_state["study_hours"] = sample["Study_Hours_Per_Day"]
            st.session_state["attendance"] = sample["Attendance_Percent"]
            st.session_state["internal_marks"] = sample["Internal_Marks"]
            st.session_state["previous_score"] = sample["Previous_Score"]
            st.session_state["assignment_score"] = sample["Assignment_Score"]
            st.session_state["class_participation"] = sample["Class_Participation"]
            st.session_state["sleep_hours"] = sample["Sleep_Hours"]
            st.rerun()

    st.markdown("")

    # ── Input Form ───────────────────────────────────────────────────────
    input_col1, input_col2 = st.columns(2)

    with input_col1:
        st.markdown("### 📚 Academic Information")
        study_hours = st.slider(
            "Study Hours Per Day",
            min_value=0.0, max_value=16.0, step=0.5,
            value=st.session_state["study_hours"],
            key="inp_study_hours",
            help="Average number of hours the student studies daily (0–16)",
        )

        attendance = st.slider(
            "Attendance Percentage",
            min_value=0.0, max_value=100.0, step=1.0,
            value=st.session_state["attendance"],
            key="inp_attendance",
            help="Percentage of classes attended (0–100%)",
        )

        internal_marks = st.number_input(
            "Internal Assessment Marks",
            min_value=0.0, max_value=100.0, step=0.5,
            value=st.session_state["internal_marks"],
            key="inp_internal",
            help="Internal assessment score out of 100",
        )

        previous_score = st.number_input(
            "Previous Exam Score",
            min_value=0.0, max_value=100.0, step=0.5,
            value=st.session_state["previous_score"],
            key="inp_previous",
            help="Score from the previous examination out of 100",
        )

        assignment_score = st.number_input(
            "Assignment Marks",
            min_value=0.0, max_value=100.0, step=0.5,
            value=st.session_state["assignment_score"],
            key="inp_assignment",
            help="Total assignment marks out of 100",
        )

        class_participation = st.slider(
            "Class Participation Score",
            min_value=0.0, max_value=10.0, step=0.5,
            value=st.session_state["class_participation"],
            key="inp_participation",
            help="Class participation rating on a scale of 0–10",
        )

    with input_col2:
        st.markdown("### 💤 Lifestyle Information")
        sleep_hours = st.slider(
            "Sleep Hours Per Day",
            min_value=0.0, max_value=24.0, step=0.5,
            value=st.session_state["sleep_hours"],
            key="inp_sleep",
            help="Average hours of sleep per day (0–24)",
        )

        # Show input summary
        st.markdown("### 📋 Input Summary")
        summary_data = {
            "Feature": [
                "Study Hours/Day", "Attendance (%)", "Internal Marks",
                "Previous Score", "Assignment Score", "Participation", "Sleep Hours/Day",
            ],
            "Value": [
                study_hours, attendance, internal_marks,
                previous_score, assignment_score, class_participation, sleep_hours,
            ],
        }
        st.dataframe(
            pd.DataFrame(summary_data),
            use_container_width=True,
            hide_index=True,
        )

    # ── Prediction Logic ─────────────────────────────────────────────────
    if predict_clicked:
        input_dict = {
            "Study_Hours_Per_Day": study_hours,
            "Attendance_Percent": attendance,
            "Internal_Marks": internal_marks,
            "Previous_Score": previous_score,
            "Assignment_Score": assignment_score,
            "Class_Participation": class_participation,
            "Sleep_Hours": sleep_hours,
        }

        # Validate inputs
        validation = validate_inputs(input_dict)
        if not validation["is_valid"]:
            for err in validation["errors"]:
                st.error(f"❌ {err}")
            return

        # Make prediction
        result = predict_score(model, scaler, input_dict)
        st.session_state["prediction_result"] = result
        st.session_state["prediction_inputs"] = input_dict

    # ── Display Prediction Result ────────────────────────────────────────
    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        input_dict = st.session_state["prediction_inputs"]

        st.markdown("---")
        st.markdown(
            '<div class="fade-in-up">',
            unsafe_allow_html=True,
        )

        # Result card
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="gauge-container">
                        {create_gauge_svg(result["predicted_score"], result["band_color"])}
                    </div>
                    <div class="band-badge band-{result['performance_band'].lower().replace(' ', '-')}">
                        {result['band_emoji']} {result['performance_band']}
                    </div>
                    <p style="color: #8b95b8; margin-top: 1rem; font-size: 0.9rem;">
                        {result['band_description']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result.get("was_clipped"):
                st.caption(
                    f"⚠️ The model's raw prediction was {result['raw_score']}, which is outside "
                    f"[0, 100]. The displayed value has been clipped. Clipping adjusts the display "
                    f"only and does not improve model accuracy."
                )

        with res_col2:
            st.markdown("### 📊 Prediction Details")

            # Show submitted inputs in a clean table
            detail_df = pd.DataFrame({
                "Input Feature": [
                    "Study Hours/Day", "Attendance (%)", "Internal Marks",
                    "Previous Score", "Assignment Score", "Class Participation",
                    "Sleep Hours/Day",
                ],
                "Submitted Value": [
                    input_dict["Study_Hours_Per_Day"],
                    input_dict["Attendance_Percent"],
                    input_dict["Internal_Marks"],
                    input_dict["Previous_Score"],
                    input_dict["Assignment_Score"],
                    input_dict["Class_Participation"],
                    input_dict["Sleep_Hours"],
                ],
            })
            st.dataframe(detail_df, use_container_width=True, hide_index=True)

            st.markdown(
                '<div class="info-banner" style="margin-top: 0.5rem;">'
                "⚠️ Performance bands are illustrative categories for visualization and "
                "do not represent official academic classifications."
                "</div>",
                unsafe_allow_html=True,
            )

            # Download report
            report_text = format_prediction_report(input_dict, result)
            st.download_button(
                label="📥 Download Prediction Report",
                data=report_text,
                file_name=f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True,
            )

            # Download as CSV
            csv_data = pd.DataFrame([{
                "Predicted_Score": result["predicted_score"],
                "Performance_Band": result["performance_band"],
                **input_dict,
            }]).to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv_data,
                file_name=f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    show_footer()


# ══════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════
def page_model_insights():
    """Render the model insights and analysis page."""
    eval_results = load_eval_results()

    st.markdown("# 🔬 Model Insights")
    st.markdown(
        '<div class="info-banner">'
        "Explore how the ML models perform, which features matter most, and how "
        "predictions compare to actual scores. Since synthetic data is used, these "
        "results demonstrate the software workflow and do not establish real-world accuracy."
        "</div>",
        unsafe_allow_html=True,
    )

    if eval_results is None:
        st.info("📂 Run `python train_model.py` first to generate model evaluation results.")
        show_footer()
        return

    # ── Tabs ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Model Comparison",
        "🎯 Actual vs Predicted",
        "📉 Residual Analysis",
        "📌 Feature Importance",
        "📖 Algorithm Explanations",
    ])

    best_model_name = eval_results["best_model"]
    models_data = eval_results["models"]

    # ── Tab 1: Model Comparison ──────────────────────────────────────────
    with tab1:
        st.markdown("### Model Evaluation Metrics")
        st.markdown(
            "Each model was trained on the same training set and evaluated on a held-out "
            "test set (20% of the data). Lower MAE/RMSE and higher R² indicate better fit."
        )

        # Comparison table
        comp_rows = []
        for name, metrics in models_data.items():
            comp_rows.append({
                "Model": name,
                "MAE": metrics["MAE"],
                "MSE": metrics["MSE"],
                "RMSE": metrics["RMSE"],
                "R² Score": metrics["R2"],
            })
        comp_df = pd.DataFrame(comp_rows).sort_values("R² Score", ascending=False)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown(f"**★ Best Model:** {best_model_name} (R² = {models_data[best_model_name]['R2']:.4f})")

        # Chart
        chart_data = []
        for name in models_data:
            for metric in ["MAE", "RMSE", "R2"]:
                chart_data.append({
                    "Model": name,
                    "Metric": "R² Score" if metric == "R2" else metric,
                    "Value": models_data[name][metric],
                })
        fig = px.bar(
            pd.DataFrame(chart_data),
            x="Model", y="Value", color="Metric", barmode="group",
            title="Model Metrics Comparison",
            color_discrete_sequence=["#4facfe", "#7c5cfc", "#10b981"],
        )
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

        # Metric explanations
        with st.expander("📖 What do these metrics mean?"):
            st.markdown("""
**MAE (Mean Absolute Error):** The average absolute difference between predicted and actual
scores. For example, an MAE of 3.0 means predictions are on average about 3 points off.

**MSE (Mean Squared Error):** The average of squared differences. It penalizes larger errors
more heavily than MAE. Lower is better.

**RMSE (Root Mean Squared Error):** The square root of MSE, in the same units as the target
variable (score points). Easier to interpret than MSE.

**R² Score (Coefficient of Determination):** How much of the variance in scores the model
explains. R² = 1.0 means perfect predictions; R² = 0.0 means no better than predicting
the average score for everyone.
            """)

    # ── Tab 2: Actual vs Predicted ───────────────────────────────────────
    with tab2:
        st.markdown("### Actual vs Predicted Scores")
        st.markdown("Points closer to the diagonal line indicate more accurate predictions.")

        selected_model = st.selectbox(
            "Select model:", list(models_data.keys()),
            key="avp_model",
        )
        preds = models_data[selected_model]["predictions"]
        actuals = models_data[selected_model]["actuals"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=actuals, y=preds, mode="markers",
            name="Predictions",
            marker=dict(color="#4facfe", size=7, opacity=0.6,
                        line=dict(color="rgba(79,172,254,0.3)", width=1)),
        ))
        # Perfect prediction line
        min_val = min(min(actuals), min(preds))
        max_val = max(max(actuals), max(preds))
        fig.add_trace(go.Scatter(
            x=[min_val, max_val], y=[min_val, max_val],
            mode="lines", name="Perfect Prediction",
            line=dict(color="#ef4444", dash="dash", width=2),
        ))
        fig.update_layout(
            title=f"{selected_model}: Actual vs Predicted",
            xaxis_title="Actual Score",
            yaxis_title="Predicted Score",
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3: Residual Analysis ─────────────────────────────────────────
    with tab3:
        st.markdown("### Residual Error Analysis")
        st.markdown(
            "Residuals are the differences between actual and predicted scores. "
            "A good model produces residuals centered around zero with no visible pattern."
        )

        selected_model_res = st.selectbox(
            "Select model:", list(models_data.keys()),
            key="res_model",
        )
        preds_r = np.array(models_data[selected_model_res]["predictions"])
        actuals_r = np.array(models_data[selected_model_res]["actuals"])
        residuals = actuals_r - preds_r

        res_col1, res_col2 = st.columns(2)

        with res_col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=preds_r, y=residuals, mode="markers",
                marker=dict(color="#7c5cfc", size=6, opacity=0.6),
                name="Residuals",
            ))
            fig.add_hline(y=0, line_dash="dash", line_color="#ef4444", line_width=1.5)
            fig.update_layout(
                title="Residuals vs Predicted",
                xaxis_title="Predicted Score",
                yaxis_title="Residual (Actual − Predicted)",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig, use_container_width=True)

        with res_col2:
            fig = px.histogram(
                x=residuals, nbins=25,
                title="Residual Distribution",
                labels={"x": "Residual", "y": "Count"},
                color_discrete_sequence=["#00f2fe"],
            )
            fig.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 4: Feature Importance ────────────────────────────────────────
    with tab4:
        st.markdown("### Feature Importance Analysis")

        fi_tabs = st.tabs(["Model-Specific Importance", "Permutation Importance"])

        with fi_tabs[0]:
            selected_fi_model = st.selectbox(
                "Select model:", list(models_data.keys()),
                key="fi_model",
            )
            fi_data = models_data[selected_fi_model]["feature_importance"]
            fi_df = pd.DataFrame(fi_data)

            importance_type = fi_df["Type"].iloc[0] if len(fi_df) > 0 else "N/A"
            st.caption(f"Type: **{importance_type}**")

            if "Absolute Coefficient" in importance_type:
                st.info(
                    "⚠️ For Linear Regression, these values are the absolute coefficients in "
                    "standardized feature space. They reflect the strength of association, not "
                    "causal importance. They differ from tree-based feature importances, which "
                    "measure impurity reduction.",
                    icon="📝",
                )

            fig = px.bar(
                fi_df, x="Importance", y="Feature", orientation="h",
                title=f"{selected_fi_model}: {importance_type}",
                color="Importance",
                color_continuous_scale=["#0a0e27", "#4facfe", "#7c5cfc"],
            )
            fig.update_layout(**PLOTLY_LAYOUT)
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

        with fi_tabs[1]:
            st.markdown(
                "Permutation importance measures how much the model's R² score drops when a "
                "single feature is randomly shuffled. It is computed on the held-out test set "
                "and is model-agnostic."
            )
            selected_pi_model = st.selectbox(
                "Select model:", list(models_data.keys()),
                key="pi_model",
            )
            pi_data = models_data[selected_pi_model]["permutation_importance"]
            pi_df = pd.DataFrame(pi_data)

            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=pi_df["Feature"], x=pi_df["Importance_Mean"],
                orientation="h",
                error_x=dict(type="data", array=pi_df["Importance_Std"].tolist(), visible=True),
                marker_color="#10b981",
                name="Mean Importance",
            ))
            fig.update_layout(
                title=f"{selected_pi_model}: Permutation Importance (Test Set)",
                xaxis_title="Mean R² Decrease",
                yaxis_title="Feature",
                **PLOTLY_LAYOUT,
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 5: Algorithm Explanations ────────────────────────────────────
    with tab5:
        st.markdown("### How the Algorithms Work")

        st.markdown("""
#### 1. Linear Regression
Linear Regression finds the best-fitting straight line (or hyperplane in higher dimensions)
through the data by minimizing the sum of squared errors between predictions and actual values.

**How it works:** It assigns a weight (coefficient) to each input feature. The prediction
is the sum of all `feature × weight` values plus a constant (intercept).

**Strengths:** Simple, interpretable, fast to train, works well when the true relationship
is approximately linear.

**Limitations:** Assumes a linear relationship. Cannot capture complex non-linear patterns.

---

#### 2. Decision Tree Regressor
A Decision Tree splits the data into smaller groups based on feature thresholds, creating
a tree-like structure. Each leaf node contains a predicted value (the average of training
samples in that group).

**How it works:** At each node, it finds the feature and threshold that best separates the
data (minimizes variance). It repeats this process recursively.

**Strengths:** Can capture non-linear relationships, easy to visualize, no need for feature
scaling.

**Limitations:** Prone to overfitting, especially with deep trees. Predictions can be
unstable — small data changes may produce very different trees.

---

#### 3. Random Forest Regressor
A Random Forest combines many decision trees (an "ensemble") and averages their predictions.
Each tree is trained on a random subset of the data and features.

**How it works:** It builds multiple trees with randomized training data (bootstrap sampling)
and random feature subsets. The final prediction is the average of all trees' predictions.

**Strengths:** Reduces overfitting compared to a single tree, handles non-linear patterns
well, provides feature importance estimates.

**Limitations:** Less interpretable than a single tree or linear model. Slower to train
with many trees. May not add much value when the true relationship is linear.
        """)

    show_footer()


# ══════════════════════════════════════════════════════════════════════════
# PAGE: DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════
def page_dataset_explorer():
    """Render the interactive dataset explorer page."""
    df = load_data()

    st.markdown("# 📋 Dataset Explorer")
    st.markdown(
        '<div class="info-banner">'
        "Browse, filter, and download the student performance dataset. "
        "⚠️ This dataset is <b>synthetic</b> — generated for demonstration purposes. "
        "Student IDs are placeholders and do not refer to real individuals."
        "</div>",
        unsafe_allow_html=True,
    )

    if df is None:
        st.info("📂 Run `python train_model.py` first to generate the dataset.")
        show_footer()
        return

    # ── Dataset Summary ──────────────────────────────────────────────────
    sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
    with sum_col1:
        st.metric("Total Rows", f"{len(df):,}")
    with sum_col2:
        st.metric("Total Columns", f"{len(df.columns)}")
    with sum_col3:
        st.metric("Avg Final Score", f"{df[TARGET_COLUMN].mean():.1f}")
    with sum_col4:
        st.metric("Score Std Dev", f"{df[TARGET_COLUMN].std():.1f}")

    st.markdown("")

    # ── Filters ──────────────────────────────────────────────────────────
    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        # Column selection
        all_cols = list(df.columns)
        selected_cols = st.multiselect(
            "Select Columns to Display",
            options=all_cols,
            default=all_cols,
        )

    with filter_col2:
        # Score filter
        score_range = st.slider(
            "Filter by Final Score",
            min_value=float(df[TARGET_COLUMN].min()),
            max_value=float(df[TARGET_COLUMN].max()),
            value=(float(df[TARGET_COLUMN].min()), float(df[TARGET_COLUMN].max())),
        )

    with filter_col3:
        # Attendance filter
        attendance_range = st.slider(
            "Filter by Attendance (%)",
            min_value=float(df["Attendance_Percent"].min()),
            max_value=float(df["Attendance_Percent"].max()),
            value=(float(df["Attendance_Percent"].min()), float(df["Attendance_Percent"].max())),
        )

    # ── Search ───────────────────────────────────────────────────────────
    search_term = st.text_input("🔍 Search by Student ID", placeholder="e.g., STU042")

    # ── Apply Filters ────────────────────────────────────────────────────
    filtered_df = df.copy()

    # Score filter
    filtered_df = filtered_df[
        (filtered_df[TARGET_COLUMN] >= score_range[0]) &
        (filtered_df[TARGET_COLUMN] <= score_range[1])
    ]

    # Attendance filter
    filtered_df = filtered_df[
        (filtered_df["Attendance_Percent"] >= attendance_range[0]) &
        (filtered_df["Attendance_Percent"] <= attendance_range[1])
    ]

    # Search filter
    if search_term:
        filtered_df = filtered_df[
            filtered_df["Student_ID"].str.contains(search_term, case=False, na=False)
        ]

    # Column selection
    if selected_cols:
        display_df = filtered_df[selected_cols]
    else:
        display_df = filtered_df

    # ── Display ──────────────────────────────────────────────────────────
    st.markdown(f"**Showing {len(display_df)} of {len(df)} records**")
    st.dataframe(display_df, use_container_width=True, height=450, hide_index=True)

    # ── Download ─────────────────────────────────────────────────────────
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label=f"📥 Download Filtered Dataset ({len(filtered_df)} rows)",
        data=csv,
        file_name="student_performance_filtered.csv",
        mime="text/csv",
    )

    # ── Descriptive Statistics ───────────────────────────────────────────
    with st.expander("📊 Descriptive Statistics"):
        st.dataframe(df[FEATURE_COLUMNS + [TARGET_COLUMN]].describe().round(2), use_container_width=True)

    show_footer()


# ══════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT PROJECT
# ══════════════════════════════════════════════════════════════════════════
def page_about():
    """Render the about/project information page."""
    st.markdown("# ℹ️ About EduPredict AI")

    st.markdown(
        """
        <div class="welcome-banner" style="text-align: left; padding: 2rem;">
            <h2 style="margin-top: 0 !important; position: relative; z-index: 1;">
                Student Performance Prediction System Using Machine Learning
            </h2>
            <p style="text-align: left; max-width: none;">
                An AI/ML-powered platform that predicts student exam scores based on academic
                and lifestyle factors, helping users understand the relationships between
                study habits, engagement, and performance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Content Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Project Overview",
        "⚙️ Technology & Algorithms",
        "📈 Advantages & Limitations",
        "📜 Disclaimer",
    ])

    with tab1:
        st.markdown("""
### Problem Statement
Predicting student academic performance is valuable for early intervention and support.
Traditional methods rely on subjective assessment, while data-driven approaches can
reveal patterns across multiple factors simultaneously.

### Objectives
1. Develop a machine learning model that predicts final exam scores from academic and
   lifestyle inputs.
2. Compare multiple regression algorithms and select the best-performing model based
   on standard evaluation metrics.
3. Build an interactive, user-friendly web application for score prediction and
   model exploration.
4. Create a project suitable for college demonstration and learning.

### Proposed Solution
EduPredict AI uses three regression algorithms — Linear Regression, Decision Tree, and
Random Forest — trained on a synthetic dataset of 500 student records. The system accepts
seven input features and predicts a final exam score out of 100, displaying the result
with performance bands and visualizations.

### System Workflow
        """)

        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 1.5rem;">
                <div style="display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 0.5rem; font-size: 0.95rem; color: #c5cae9;">
                    <span style="background: rgba(79,172,254,0.12); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid rgba(79,172,254,0.2);">📝 Student Inputs</span>
                    <span style="color: #4facfe;">→</span>
                    <span style="background: rgba(124,92,252,0.12); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid rgba(124,92,252,0.2);">✅ Input Validation</span>
                    <span style="color: #4facfe;">→</span>
                    <span style="background: rgba(0,242,254,0.12); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid rgba(0,242,254,0.2);">⚙️ Feature Scaling</span>
                    <span style="color: #4facfe;">→</span>
                    <span style="background: rgba(16,185,129,0.12); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid rgba(16,185,129,0.2);">🤖 Trained ML Model</span>
                    <span style="color: #4facfe;">→</span>
                    <span style="background: rgba(245,158,11,0.12); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid rgba(245,158,11,0.2);">🎯 Predicted Score</span>
                    <span style="color: #4facfe;">→</span>
                    <span style="background: rgba(239,68,68,0.12); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid rgba(239,68,68,0.2);">📊 Result Display</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        st.markdown("""
### Technology Stack

| Component | Technology |
|-----------|-----------|
| Backend & ML | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| EDA Visualization | Matplotlib, Seaborn |
| Interactive Charts | Plotly |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Styling | Custom CSS |

### Algorithms Used

**1. Linear Regression** — Baseline model. Finds optimal linear coefficients to minimize
squared prediction errors. Best suited when the true relationship is approximately linear.

**2. Decision Tree Regressor** — Splits data into subgroups using feature thresholds to
form a tree structure. Can capture non-linear patterns but may overfit.

**3. Random Forest Regressor** — Ensemble of many decision trees with randomized training.
Reduces overfitting and often provides better generalization than a single tree.

### Input Features

| # | Feature | Range | Description |
|---|---------|-------|-------------|
| 1 | Study Hours/Day | 0–16 | Average daily study hours |
| 2 | Attendance (%) | 0–100 | Class attendance percentage |
| 3 | Internal Marks | 0–100 | Internal assessment score |
| 4 | Previous Score | 0–100 | Previous examination score |
| 5 | Assignment Score | 0–100 | Total assignment marks |
| 6 | Class Participation | 0–10 | Participation rating |
| 7 | Sleep Hours/Day | 0–24 | Average daily sleep hours |

**Target:** Final Exam Score (0–100)
        """)

    with tab3:
        st.markdown("""
### Advantages
- **Multiple model comparison** — Evaluates three different algorithms and selects the best
- **Interactive predictions** — Real-time score prediction with an intuitive interface
- **Transparent evaluation** — All metrics are computed from actual data, never hardcoded
- **Feature analysis** — Permutation importance and model-specific feature rankings
- **Downloadable reports** — Export predictions and datasets as files
- **Clean architecture** — Modular code with separate data, model, and UI layers
- **Beginner-friendly** — Clear documentation and simple setup

### Limitations
- **Synthetic data** — The model is trained on generated data and does not reflect real
  student populations. Evaluation metrics demonstrate the workflow, not real-world accuracy.
- **Limited features** — Only seven input features are used. Real performance depends on
  many more factors (socioeconomic, psychological, teaching quality, etc.).
- **No causal claims** — Observed correlations do not imply causation. The model identifies
  associations, not causes of performance.
- **Linear assumptions** — If Linear Regression is the best model, the system primarily
  captures linear relationships and may miss complex interactions.
- **No time-series** — The model treats each student independently and does not account for
  temporal patterns or trends.

### Future Enhancements
1. Use real-world student performance datasets (with proper ethical approvals)
2. Add more features (socioeconomic factors, learning style, extra-curricular activities)
3. Implement classification for grade prediction alongside regression
4. Add a feedback loop for model improvement over time
5. Deploy to a cloud platform for wider access
6. Implement user authentication and multi-student tracking
7. Add SHAP-based explainability for individual predictions
        """)

    with tab4:
        st.markdown("""
### Important Disclaimer

> **This application provides estimated scores generated by machine learning models
> trained on synthetic data. It should NOT be used as the sole basis for academic
> decisions, student evaluations, or institutional policies.**

**Key points:**
- The dataset is entirely synthetic and generated for demonstration purposes.
- Student IDs are placeholders and do not refer to real individuals.
- Performance bands (Excellent, Good, Developing, Needs Support) are illustrative
  categories and do not correspond to official academic classifications.
- Model evaluation metrics demonstrate the software pipeline and do not establish
  real-world predictive accuracy.
- Observed feature associations do not imply causal relationships.
- The model's predictions are probabilistic estimates with inherent uncertainty.

**This project is designed as a college mini-project for learning machine learning
concepts and building interactive applications.**
        """)

    show_footer()


# ══════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════
def main():
    """Main application entry point."""
    load_css()

    # Render sidebar and get selected page
    page = render_sidebar()

    # Handle navigation from buttons (session state override)
    if "nav_page" in st.session_state:
        page = st.session_state.pop("nav_page")

    # Route to the correct page
    if "Dashboard" in page:
        page_dashboard()
    elif "Predict" in page:
        page_predict_score()
    elif "Model" in page:
        page_model_insights()
    elif "Dataset" in page:
        page_dataset_explorer()
    elif "About" in page:
        page_about()
    else:
        page_dashboard()


if __name__ == "__main__":
    main()
