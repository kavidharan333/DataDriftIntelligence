import os
import streamlit as st
import pandas as pd
import plotly.express as px

from modules.data_preprocessing import load_data
from modules.dataset_creator import (
    create_datasets,
    introduce_drift
)

from modules.drift_detector import (
    calculate_drift,
    calculate_drift_severity,
    get_most_drifted_features,
    get_most_stable_features
)

from modules.anomaly_detector import detect_anomalies

from modules.model_health import (
    calculate_model_health,
    get_health_status
)

from modules.recommendation_engine import (
    generate_recommendation
)

from modules.psi_detector import calculate_psi
from modules.ks_detector import perform_ks_test

from modules.report_generator import (
    generate_pdf_report
)


st.set_page_config(
    page_title="AI-Powered Data Drift Intelligence Platform",
    layout="wide"
)

st.title(
    "AI-Powered Data Drift Intelligence Platform v2"
)


def read_uploaded_file(file):

    if file.name.endswith(".csv"):
        return pd.read_csv(file)

    return pd.read_excel(
        file,
        engine="openpyxl"
    )

st.sidebar.header("Dataset Input")

demo_mode = st.sidebar.checkbox(
    "Use Demo Dataset",
    value=True
)

train_file = st.sidebar.file_uploader(
    "Upload Historical Dataset",
    type=["csv", "xlsx"]
)

current_file = st.sidebar.file_uploader(
    "Upload Current Dataset",
    type=["csv", "xlsx"]
)

if demo_mode:

    df = load_data(
        "data/Telco_customer_churn.xlsx"
    )

    train_df, current_df = create_datasets(df)

    current_df = introduce_drift(
        current_df
    )

else:

    if train_file is None or current_file is None:

        st.info(
            "Please upload both datasets."
        )
        st.stop()

    train_df = read_uploaded_file(
        train_file
    )

    current_df = read_uploaded_file(
        current_file
    )

    if list(train_df.columns) != list(
        current_df.columns
    ):

        st.error(
            "Dataset columns do not match."
        )
        st.stop()

drift_df = calculate_drift(
    train_df,
    current_df
)

drift_score = calculate_drift_severity(
    drift_df
)

anomaly_count = detect_anomalies(
    current_df
)


numeric_cols = train_df.select_dtypes(
    include=["int64", "float64"]
).columns

if len(numeric_cols) == 0:

    st.error(
        "No numerical columns found."
    )

    st.stop()

selected_feature = numeric_cols[0]

psi_score = calculate_psi(
    train_df[selected_feature],
    current_df[selected_feature]
)

ks_stat, p_value = perform_ks_test(
    train_df[selected_feature],
    current_df[selected_feature]
)


health_score = calculate_model_health(
    drift_score,
    psi_score
)

health_status = get_health_status(
    health_score
)


recommendation = generate_recommendation(
    drift_score,
    psi_score,
    p_value
)


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Drift Severity",
        drift_score
    )

with col2:
    st.metric(
        "Anomalies",
        anomaly_count
    )

with col3:
    st.metric(
        "Health Score",
        health_score
    )

with col4:
    st.metric(
        "PSI Score",
        psi_score
    )


st.divider()

st.subheader(
    "Feature Drift Analysis"
)

st.dataframe(
    drift_df,
    use_container_width=True
)


st.subheader(
    "Feature Drift Visualization"
)

fig = px.bar(
    drift_df,
    x="Feature",
    y="Drift %",
    color="Status"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


col1, col2 = st.columns(2)

with col1:

    st.subheader(
        "Top Drifted Features"
    )

    st.dataframe(
        get_most_drifted_features(
            drift_df
        )
    )

with col2:

    st.subheader(
        "Top Stable Features"
    )

    st.dataframe(
        get_most_stable_features(
            drift_df
        )
    )


st.divider()

st.subheader(
    "Statistical Drift Metrics"
)

st.write(
    f"Feature Used : {selected_feature}"
)

st.write(
    f"PSI Score : {psi_score}"
)

st.write(
    f"KS Statistic : {ks_stat}"
)

st.write(
    f"P Value : {p_value}"
)


st.divider()

st.subheader(
    "Model Health"
)

st.success(
    f"{health_status} ({health_score})"
)


st.subheader(
    "Recommendation Engine"
)

st.warning(
    recommendation
)

csv = drift_df.to_csv(
    index=False
)

st.download_button(
    "Download Drift Report CSV",
    csv,
    file_name="drift_report.csv",
    mime="text/csv"
)


os.makedirs(
    "reports",
    exist_ok=True
)

pdf_file = "reports/data_drift_report.pdf"

generate_pdf_report(
    pdf_file,
    drift_score,
    anomaly_count,
    health_score,
    health_status,
    psi_score,
    ks_stat,
    p_value,
    recommendation
)

with open(
    pdf_file,
    "rb"
) as file:

    st.download_button(
        "Download PDF Report",
        file,
        file_name="data_drift_report.pdf",
        mime="application/pdf"
    )

