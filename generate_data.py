"""
Generate a realistic synthetic Telecom Customer Churn dataset.

The data is engineered to contain genuine, learnable signal (so models behave
realistically) while resembling the well-known Telco Churn schema. No internet
access required, fully reproducible via a fixed random seed.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 7043  # same size as the classic IBM Telco Churn dataset


def make_data(n=N):
    # --- Demographics ---------------------------------------------------
    gender = RNG.choice(["Female", "Male"], size=n)
    senior = RNG.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = RNG.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = RNG.choice(["Yes", "No"], size=n, p=[0.30, 0.70])

    # --- Account ---------------------------------------------------------
    tenure = RNG.integers(0, 73, size=n)  # months
    contract = RNG.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.21, 0.24]
    )
    paperless = RNG.choice(["Yes", "No"], size=n, p=[0.59, 0.41])
    payment = RNG.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # --- Services --------------------------------------------------------
    phone = RNG.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    internet = RNG.choice(
        ["Fiber optic", "DSL", "No"], size=n, p=[0.44, 0.34, 0.22]
    )
    has_net = internet != "No"

    def addon(p_yes):
        out = np.where(
            has_net,
            RNG.choice(["Yes", "No"], size=n, p=[p_yes, 1 - p_yes]),
            "No internet service",
        )
        return out

    online_security = addon(0.35)
    online_backup = addon(0.40)
    device_protection = addon(0.40)
    tech_support = addon(0.35)
    streaming_tv = addon(0.50)
    streaming_movies = addon(0.50)

    # --- Charges ---------------------------------------------------------
    base = 20 + np.where(internet == "Fiber optic", 45, np.where(internet == "DSL", 25, 0))
    addon_cost = (
        (online_security == "Yes") * 5
        + (online_backup == "Yes") * 5
        + (device_protection == "Yes") * 5
        + (tech_support == "Yes") * 5
        + (streaming_tv == "Yes") * 10
        + (streaming_movies == "Yes") * 10
        + (phone == "Yes") * 5
    )
    monthly = np.round(base + addon_cost + RNG.normal(0, 3, n), 2).clip(18.25, 120)
    total = np.round(monthly * tenure + RNG.normal(0, 20, n), 2).clip(0, None)

    # --- Churn signal (logit model) ------------------------------------
    z = (
        -1.6
        + 1.5 * (contract == "Month-to-month")
        - 1.1 * (contract == "Two year")
        + 0.9 * (internet == "Fiber optic")
        - 0.9 * (tenure > 24)
        + 0.6 * (tenure < 6)
        + 0.7 * (payment == "Electronic check")
        - 0.5 * (online_security == "Yes")
        - 0.5 * (tech_support == "Yes")
        + 0.4 * senior
        - 0.3 * (partner == "Yes")
        + 0.012 * (monthly - 65)
        + RNG.normal(0, 0.5, n)
    )
    p_churn = 1 / (1 + np.exp(-z))
    churn = np.where(RNG.random(n) < p_churn, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": [f"{i:04d}-CUST" for i in range(n)],
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": churn,
        }
    )

    # --- Inject realistic dirtiness ------------------------------------
    # 1) TotalCharges as blanks for brand-new (tenure==0) customers
    df["TotalCharges"] = df["TotalCharges"].astype(object)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "
    # 2) A handful of duplicated rows
    dups = df.sample(11, random_state=1)
    df = pd.concat([df, dups], ignore_index=True)
    # 3) Some missing SeniorCitizen values
    miss_idx = RNG.choice(df.index, size=30, replace=False)
    df.loc[miss_idx, "SeniorCitizen"] = np.nan

    return df


if __name__ == "__main__":
    df = make_data()
    df.to_csv("data/telco_churn.csv", index=False)
    print("Wrote data/telco_churn.csv", df.shape)
    print("Churn rate:", (df["Churn"] == "Yes").mean().round(3))
