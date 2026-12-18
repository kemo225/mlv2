from pathlib import Path
import logging
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import app_metrics


# ---------------------------------------------------------
# Page configuration and paths
# ---------------------------------------------------------
st.set_page_config(
    page_title="Weather & Air Quality Intelligence",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
logger = logging.getLogger(__name__)
app_metrics.start_metrics_server()


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #f4f8fc 0%, #f8fbfd 48%, #f4f8fc 100%);
        color: #183247;
    }

    [data-testid="stHeader"] {
        background: rgba(244, 248, 252, 0.85);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102d43 0%, #16445a 100%);
    }

    [data-testid="stSidebar"] * {
        color: #f4f8fb !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255,255,255,0.07);
        padding: 10px 12px;
        border-radius: 10px;
        margin-bottom: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.15);
    }

    .brand-mark {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        color: #72d6cf;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .hero {
        background: linear-gradient(120deg, #12364d 0%, #176078 58%, #1a8a91 100%);
        padding: 30px 34px;
        border-radius: 22px;
        color: white;
        margin: 4px 0 26px 0;
        box-shadow: 0 12px 30px rgba(19, 64, 85, 0.13);
    }

    .hero h1 {
        color: white !important;
        font-size: 31px !important;
        font-weight: 800 !important;
        margin: 0 0 8px 0 !important;
    }

    .hero p {
        color: #d9edf0 !important;
        font-size: 15px;
        margin: 0;
        max-width: 760px;
        line-height: 1.65;
    }

    .section-heading {
        color: #163c52;
        font-size: 21px;
        font-weight: 750;
        margin: 12px 0 14px 0;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5edf3;
        padding: 17px 19px;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(23, 59, 79, 0.045);
    }

    div[data-testid="stMetricLabel"] {
        color: #61798a;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #153f56;
        font-weight: 800;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px;
    }

    .info-strip {
        background: #e8f5f5;
        border-left: 4px solid #239b9a;
        padding: 13px 16px;
        border-radius: 10px;
        color: #285767;
        margin: 8px 0 20px 0;
        font-size: 14px;
    }

    .footer {
        color: #78909f;
        text-align: center;
        font-size: 12px;
        padding: 25px 0 8px 0;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #176078, #239b9a);
        color: white;
        border: 0;
        border-radius: 11px;
        padding: 10px 20px;
        font-weight: 700;
        min-height: 44px;
    }

    div.stButton > button:hover {
        background: linear-gradient(90deg, #124b63, #197f83);
        color: white;
        border: 0;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #e5edf3;
        border-radius: 12px;
        overflow: hidden;
    }

    h2, h3 {
        color: #163c52 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Data and model loading
# ---------------------------------------------------------
def require_file(filename: str) -> Path:
    path = MODEL_DIR / filename
    if not path.is_file():
        logger.error("Required application file is missing: %s", path)
        app_metrics.record_error("missing_file")
        st.error(
            f"Required file not found: `{path}`. "
            "Make sure the `models` folder is next to `app.py` and contains all project files."
        )
        st.stop()
    return path


def load_serialized_artifact(filename: str):
    path = require_file(filename)
    try:
        return joblib.load(path)
    except Exception as error:
        logger.exception("Could not load required model artifact %s", path)
        app_metrics.record_error("model_load")
        st.error(
            f"Could not load required model artifact `{path}`: {error}. "
            "Check that the artifact is intact and that the installed Python, NumPy, "
            "SciPy, and scikit-learn versions match the versions used to create it."
        )
        st.stop()


@st.cache_data
def load_data():
    return pd.read_csv(require_file("cleaned_air_quality.csv"))


@st.cache_data
def load_results():
    return pd.read_csv(require_file("model_results.csv"))


@st.cache_data
def load_evaluation():
    return pd.read_csv(require_file("evaluation_data.csv"))


@st.cache_resource
def load_model():
    return load_serialized_artifact("best_model.pkl")


@st.cache_resource
def load_features():
    return load_serialized_artifact("model_features.pkl")


@st.cache_resource
def load_best_model_name():
    return load_serialized_artifact("best_model_name.pkl")


df = load_data()
results = load_results()
evaluation_data = load_evaluation()
best_model = load_model()
features = load_features()
best_model_name = load_best_model_name()

if "aqi" not in df.columns:
    app_metrics.record_error("invalid_dataset")
    st.error("The dataset does not contain the required `aqi` column.")
    st.stop()

app_metrics.record_dataset(df)
app_metrics.record_model(best_model_name)


# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 10px 4px 22px 4px;">
            <div style="font-size:34px;">🌤️</div>
            <div style="font-size:19px;font-weight:800;line-height:1.3;">Weather & Air</div>
            <div style="font-size:19px;font-weight:800;color:#72d6cf;">Intelligence</div>
            <div style="font-size:11px;letter-spacing:1.5px;opacity:.7;margin-top:8px;">
                DATA • ANALYSIS • PREDICTION
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "EXPLORE",
        [
            "EDA Dashboard",
            "AQI Prediction",
            "Model Evaluation",
            "Dataset Information",
        ],
        format_func=lambda item: {
            "EDA Dashboard": "📊  Overview Dashboard",
            "AQI Prediction": "🌫️  AQI Prediction",
            "Model Evaluation": "🎯  Model Performance",
            "Dataset Information": "🗂️  Dataset Details",
        }[item],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("Air-quality insights powered by machine learning.")


# ---------------------------------------------------------
# Shared page header
# ---------------------------------------------------------
page_content = {
    "EDA Dashboard": (
        "Air Quality Overview",
        "Explore air-quality patterns, compare locations, and understand how AQI changes over time.",
    ),
    "AQI Prediction": (
        "Predict Air Quality",
        "Enter pollutant and environmental measurements to estimate the Air Quality Index.",
    ),
    "Model Evaluation": (
        "Model Performance",
        "Review the selected model, compare evaluation metrics, and inspect prediction errors.",
    ),
    "Dataset Information": (
        "Explore the Dataset",
        "A closer look at the data used for analysis and machine-learning experiments.",
    ),
}

heading, description = page_content[page]
app_metrics.record_page_view(page)
st.markdown(
    f"""
    <div class="hero">
        <div class="brand-mark">WEATHER & AIR QUALITY INTELLIGENCE</div>
        <h1>{heading}</h1>
        <p>{description}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 1. EDA Dashboard
# ---------------------------------------------------------
if page == "EDA Dashboard":
    st.markdown('<div class="section-heading">Key Indicators</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Average AQI", f"{df['aqi'].mean():.2f}", help="Mean Air Quality Index across all records.")
    with col2:
        if "pm2_5" in df.columns:
            st.metric("Average PM2.5", f"{df['pm2_5'].mean():.2f}")
        else:
            st.metric("Dataset Records", f"{len(df):,}")
    with col3:
        st.metric("AQI Records", f"{len(df):,}")
    with col4:
        if "co" in df.columns:
            st.metric("Average CO", f"{df['co'].mean():.2f}")
        else:
            st.metric("Data Features", f"{df.shape[1]:,}")

    st.markdown(
        '<div class="info-strip">Use the charts below to explore yearly and seasonal AQI trends, '
        'and identify locations with higher average AQI.</div>',
        unsafe_allow_html=True,
    )

    if "date" in df.columns:
        chart_df = df.copy()
        chart_df["date"] = pd.to_datetime(chart_df["date"], errors="coerce")
        chart_df = chart_df.dropna(subset=["date"])

        left, right = st.columns(2)
        with left:
            st.markdown("### 📈 Average AQI Over Time")
            yearly = chart_df.groupby(chart_df["date"].dt.year)["aqi"].mean()
            yearly.index.name = "Year"
            st.line_chart(yearly, use_container_width=True)
        with right:
            st.markdown("### 🗓️ Average AQI by Month")
            monthly = chart_df.groupby(chart_df["date"].dt.month)["aqi"].mean()
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            monthly.index = [month_names[int(month) - 1] for month in monthly.index]
            st.line_chart(monthly, use_container_width=True)

    left, right = st.columns(2)
    with left:
        if "county" in df.columns:
            st.markdown("### 📍 Average AQI by County")
            county_data = (
                df.groupby("county")["aqi"].mean().sort_values(ascending=False).head(10)
            )
            st.bar_chart(county_data, use_container_width=True)
    with right:
        if "sitename" in df.columns:
            st.markdown("### 🏭 Top 10 Monitoring Stations")
            station_data = (
                df.groupby("sitename")["aqi"].mean().sort_values(ascending=False).head(10)
            )
            st.bar_chart(station_data, use_container_width=True)


# ---------------------------------------------------------
# 2. AQI Prediction
# ---------------------------------------------------------
elif page == "AQI Prediction":
    st.markdown(
        '<div class="info-strip">Enter values within the observed range of the training dataset. '
        'The trained machine-learning model will use these values to estimate AQI.</div>',
        unsafe_allow_html=True,
    )

    input_values = {}
    cols = st.columns(3)

    for index, feature in enumerate(features):
        if feature not in df.columns:
            st.error(f"The model feature `{feature}` was not found in the dataset.")
            st.stop()

        with cols[index % 3]:
            feature_series = pd.to_numeric(df[feature], errors="coerce").dropna()
            if feature_series.empty:
                st.error(f"No numeric values are available for feature `{feature}`.")
                st.stop()

            min_value = float(feature_series.min())
            max_value = float(feature_series.max())
            default_value = float(feature_series.median())

            # Streamlit number_input requires a valid range.
            if min_value == max_value:
                input_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    value=default_value,
                    format="%.4f",
                    key=f"prediction_{feature}",
                )
            else:
                input_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=min_value,
                    max_value=max_value,
                    value=min(max(default_value, min_value), max_value),
                    format="%.4f",
                    key=f"prediction_{feature}",
                )

    st.markdown("---")
    if st.button("✨  Predict AQI", use_container_width=True):
        prediction_started = time.perf_counter()
        try:
            input_df = pd.DataFrame([input_values])[list(features)]
            prediction_value = float(best_model.predict(input_df)[0])
            app_metrics.record_prediction(
                prediction_value, time.perf_counter() - prediction_started
            )

            if prediction_value <= 50:
                category = "Good"
                advice = "Air quality is considered satisfactory."
                category_color = "#16866d"
            elif prediction_value <= 100:
                category = "Moderate"
                advice = "Air quality is acceptable; unusually sensitive people may be affected."
                category_color = "#a47a19"
            elif prediction_value <= 150:
                category = "Unhealthy for Sensitive Groups"
                advice = "Sensitive groups may experience health effects."
                category_color = "#c27627"
            elif prediction_value <= 200:
                category = "Unhealthy"
                advice = "Some members of the general public may experience health effects."
                category_color = "#c45151"
            elif prediction_value <= 300:
                category = "Very Unhealthy"
                advice = "Health alert: the risk of health effects is increased."
                category_color = "#8655a5"
            else:
                category = "Hazardous"
                advice = "Health warning: everyone may experience more serious health effects."
                category_color = "#7c354b"

            st.markdown(
                f"""
                <div style="background:white;border:1px solid #e5edf3;border-radius:18px;
                            padding:24px;margin-top:18px;text-align:center;">
                    <div style="color:#688091;font-size:13px;font-weight:700;letter-spacing:1px;">
                        PREDICTED AIR QUALITY INDEX
                    </div>
                    <div style="font-size:48px;font-weight:800;color:#153f56;margin:8px 0;">
                        {prediction_value:.2f}
                    </div>
                    <div style="display:inline-block;background:{category_color};color:white;
                                padding:7px 16px;border-radius:30px;font-weight:700;">
                        {category}
                    </div>
                    <div style="color:#60798a;margin-top:14px;">{advice}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"Model used: {best_model_name}")
        except Exception as error:
            app_metrics.record_error("prediction")
            st.error(f"Prediction could not be completed: {error}")


# ---------------------------------------------------------
# 3. Model Evaluation
# ---------------------------------------------------------
elif page == "Model Evaluation":
    st.markdown("### 🏆 Model Comparison")
    st.dataframe(results, use_container_width=True, hide_index=True)

    st.markdown(
        f'<div class="info-strip">Best performing model selected for prediction: '
        f'<strong>{best_model_name}</strong></div>',
        unsafe_allow_html=True,
    )

    if "Model" in results.columns and not results[results["Model"] == best_model_name].empty:
        best_row = results[results["Model"] == best_model_name].iloc[0]
        metric_columns = st.columns(3)
        for column, label, key in zip(
            metric_columns,
            ["MAE", "RMSE", "R² Score"],
            ["MAE", "RMSE", "R2 Score"],
        ):
            with column:
                st.metric(label, f"{best_row[key]:.4f}")

    st.markdown("---")
    st.markdown("### 📉 Actual vs Predicted AQI")

    plot_df = evaluation_data.copy()
    plot_df = plot_df.sort_values("actual")
    if len(plot_df) > 1000:
        sample_indices = np.linspace(0, len(plot_df) - 1, 1000).astype(int)
        plot_df = plot_df.iloc[sample_indices]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(plot_df["actual"].values, label="Actual AQI", linewidth=2)
    ax.plot(plot_df["predicted"].values, label="Predicted AQI", linewidth=2, alpha=0.85)
    ax.set_xlabel("Observations")
    ax.set_ylabel("AQI")
    ax.set_title("Actual vs Predicted AQI", pad=14, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("### 📊 Prediction Error by AQI Range")
    eval_df = evaluation_data.copy()
    eval_df["error"] = (eval_df["actual"] - eval_df["predicted"]).abs()

    bins = [0, 25, 50, 75, 100, 127]
    labels = ["0–25", "26–50", "51–75", "76–100", "101–127"]
    eval_df["aqi_range"] = pd.cut(
        eval_df["actual"], bins=bins, labels=labels, include_lowest=True
    )
    mae_by_range = eval_df.groupby("aqi_range", observed=False)["error"].mean()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(mae_by_range.index.astype(str), mae_by_range.values)
    ax.set_xlabel("Actual AQI Range")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Prediction Error by AQI Range", pad=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("### 🧭 Distribution of Prediction Errors")
    residuals = evaluation_data["predicted"] - evaluation_data["actual"]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(residuals, bins=50)
    ax.axvline(0, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Residual (Predicted − Actual)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Prediction Errors", pad=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------
# 4. Dataset Information
# ---------------------------------------------------------
elif page == "Dataset Information":
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Total Columns", f"{df.shape[1]:,}")
    with col3:
        st.metric("Duplicate Records", f"{df.duplicated().sum():,}")

    st.markdown("---")
    st.markdown("### 👀 Dataset Preview")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)

    st.markdown("### 📋 Descriptive Statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Weather & Air Quality Intelligence · Data Analysis & Machine Learning
    </div>
    """,
    unsafe_allow_html=True,
)
