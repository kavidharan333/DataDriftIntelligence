from modules.psi_detector import calculate_psi
from modules.ks_detector import perform_ks_test
from modules.drift_detector import (
    calculate_drift,
    calculate_drift_severity,
    get_most_drifted_features,
    get_most_stable_features
)
from modules.data_preprocessing import load_data
from modules.dataset_creator import (
    create_datasets,
    introduce_drift
)
from modules.drift_detector import (
    calculate_drift,
    calculate_drift_severity
)
from modules.anomaly_detector import (
    detect_anomalies
)
from modules.model_health import (
    calculate_model_health,
    get_health_status
)
from modules.recommendation_engine import (
    generate_recommendation
)

df = load_data(
    "data/Telco_customer_churn.xlsx"
)

train_df, current_df = create_datasets(df)

current_df = introduce_drift(current_df)

drift_df = calculate_drift(
    train_df,
    current_df
)

print("\n===== DRIFT ANALYSIS =====\n")
print(drift_df)


drift_score = calculate_drift_severity(
    drift_df
)

print("\nDrift Severity Index")
print(drift_score)

anomaly_count = detect_anomalies(
    current_df
)

print("\nAnomalies Detected")
print(anomaly_count)

health_score = calculate_model_health(
    drift_score,
    anomaly_count,
    len(current_df)
)

health_status = get_health_status(
    health_score
)

print("\nModel Health Score")
print(health_score)

print("\nHealth Status")
print(health_status)

recommendation = generate_recommendation(
    drift_score,
    anomaly_count
)

print("\n===== RECOMMENDATION =====\n")
print(recommendation)

psi_score = calculate_psi(
    train_df["Monthly Charges"],
    current_df["Monthly Charges"]
)

print("\n===== FEATURE STABILITY RANKING =====\n")

most_drifted = get_most_drifted_features(drift_df)

most_stable = get_most_stable_features(drift_df)

print("Most Drifted Features\n")
print(
    most_drifted[
        ["Feature", "Drift %", "Status"]
    ]
)

print("\nMost Stable Features\n")
print(
    most_stable[
        ["Feature", "Drift %", "Status"]
    ]
)


most_drifted = get_most_drifted_features(drift_df)

most_stable = get_most_stable_features(drift_df)

print("\nTOP DRIFTED FEATURES\n")

for i, row in enumerate(
    most_drifted.iterrows(),
    start=1
):
    print(
        f"{i}. {row[1]['Feature']} ({row[1]['Drift %']}%)"
    )

print("\nTOP STABLE FEATURES\n")

for i, row in enumerate(
    most_stable.iterrows(),
    start=1
):
    print(
        f"{i}. {row[1]['Feature']} ({row[1]['Drift %']}%)"
    )
    
print("\nPSI Score")
print(psi_score)

ks_stat, p_value = perform_ks_test(
    train_df["Monthly Charges"],
    current_df["Monthly Charges"]
)

print("\nKS Statistic")
print(ks_stat)

print("\nP Value")
print(p_value)