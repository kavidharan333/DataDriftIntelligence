import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_excel("data/Telco_customer_churn.xlsx")

train_df, current_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42
)

current_df["Monthly Charges"] *= 1.25
current_df["Tenure Months"] += 8

train_df.to_excel(
    "data/historical_data.xlsx",
    index=False
)

current_df.to_excel(
    "data/current_data.xlsx",
    index=False
)

print("Files Created")