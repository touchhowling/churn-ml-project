"""
End-to-end churn modeling: clean -> EDA -> preprocess -> model -> evaluate.
Saves figures to figures/ and metrics to figures/metrics.json so the Word
report and slides can quote the exact numbers the notebook produces.
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]


def load_clean():
    df = pd.read_csv("data/telco_churn.csv")
    # 1) Drop exact duplicates
    df = df.drop_duplicates()
    # 2) TotalCharges: blanks -> NaN -> numeric -> impute with 0 (new customers)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    # 3) SeniorCitizen missing -> mode (0)
    df["SeniorCitizen"] = df["SeniorCitizen"].fillna(0).astype(int)
    # 4) Target to binary
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["customerID"]).reset_index(drop=True)
    return df


def eda(df):
    # Churn distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    rate = df["Churn"].mean()
    counts = df["Churn"].value_counts().sort_index()
    ax.bar(["Retained", "Churned"], counts.values, color=["#16a34a", "#dc2626"])
    ax.set_title(f"Churn Distribution (overall rate = {rate:.1%})")
    ax.set_ylabel("Customers")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 30, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/01_churn_distribution.png", dpi=130)
    plt.close(fig)

    # Churn by contract
    fig, ax = plt.subplots(figsize=(6, 4))
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index")[1].sort_values()
    ct.plot(kind="barh", color="#dc2626", ax=ax)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Churn rate")
    for i, v in enumerate(ct.values):
        ax.text(v + 0.005, i, f"{v:.0%}", va="center")
    fig.tight_layout()
    fig.savefig("figures/02_churn_by_contract.png", dpi=130)
    plt.close(fig)

    # Tenure distribution by churn
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, color in [(0, "#16a34a"), (1, "#dc2626")]:
        sns.kdeplot(
            df.loc[df["Churn"] == label, "tenure"], fill=True, alpha=0.4,
            color=color, label="Churned" if label else "Retained", ax=ax,
        )
    ax.set_title("Tenure Distribution by Churn")
    ax.set_xlabel("Tenure (months)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/03_tenure_by_churn.png", dpi=130)
    plt.close(fig)

    # Monthly charges by churn
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges",
                palette=["#16a34a", "#dc2626"], ax=ax)
    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_title("Monthly Charges by Churn")
    fig.tight_layout()
    fig.savefig("figures/04_monthlycharges_by_churn.png", dpi=130)
    plt.close(fig)


def build_preprocessor(X):
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
        ]
    )
    return pre


def main():
    df = load_clean()
    eda(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pre = build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=25),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, random_state=42),
    }

    results = {}
    roc_data = {}
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
        }
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_data[name] = (fpr.tolist(), tpr.tolist())
        fitted[name] = pipe
        print(f"{name:22s} AUC={results[name]['roc_auc']:.3f} "
              f"F1={results[name]['f1']:.3f} Recall={results[name]['recall']:.3f}")

    # Pick best by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best = fitted[best_name]

    # ROC comparison plot
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for (name, (fpr, tpr)), color in zip(roc_data.items(), PALETTE):
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/05_roc_comparison.png", dpi=130)
    plt.close(fig)

    # Model comparison bar (AUC + F1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    aucs = [results[n]["roc_auc"] for n in names]
    f1s = [results[n]["f1"] for n in names]
    xpos = np.arange(len(names))
    ax.bar(xpos - 0.2, aucs, 0.4, label="ROC-AUC", color="#2563eb")
    ax.bar(xpos + 0.2, f1s, 0.4, label="F1", color="#ea580c")
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_title("Model Performance Comparison")
    ax.legend()
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig("figures/06_model_comparison.png", dpi=130)
    plt.close(fig)

    # Confusion matrix for best
    proba_best = best.predict_proba(X_test)[:, 1]
    pred_best = (proba_best >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred_best)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"], ax=ax)
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig("figures/07_confusion_matrix.png", dpi=130)
    plt.close(fig)

    # Feature importance (best if tree-based, else use Random Forest)
    fi_model_name = best_name if best_name in ("Random Forest", "Gradient Boosting", "Decision Tree") else "Random Forest"
    fi_pipe = fitted[fi_model_name]
    ohe = fi_pipe.named_steps["pre"].named_transformers_["cat"]
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    feat_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    importances = fi_pipe.named_steps["clf"].feature_importances_
    fi = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(7, 5))
    fi.sort_values().plot(kind="barh", color="#9333ea", ax=ax)
    ax.set_title(f"Top Churn Drivers — {fi_model_name}")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig("figures/08_feature_importance.png", dpi=130)
    plt.close(fig)

    # --- Business impact / cost-benefit at chosen threshold -----------
    # Assumptions
    avg_monthly = float(df["MonthlyCharges"].mean())
    clv_months = 18          # expected retained lifetime (months)
    clv = avg_monthly * clv_months
    retention_offer = 0.20 * avg_monthly * 3  # 20% off for 3 months
    save_rate = 0.30         # % of contacted true churners actually saved
    tn, fp, fn, tp = cm.ravel()
    # Customers we target = predicted churn = tp + fp
    saved = tp * save_rate
    revenue_saved = saved * clv
    campaign_cost = (tp + fp) * retention_offer
    net_benefit = revenue_saved - campaign_cost
    roi = net_benefit / campaign_cost if campaign_cost else 0

    business = {
        "avg_monthly_charge": round(avg_monthly, 2),
        "assumed_clv_months": clv_months,
        "estimated_clv": round(clv, 2),
        "retention_offer_cost_per_customer": round(retention_offer, 2),
        "assumed_save_rate": save_rate,
        "test_set_size": int(len(y_test)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "customers_targeted": int(tp + fp),
        "estimated_customers_saved": round(saved, 1),
        "revenue_saved": round(revenue_saved, 2),
        "campaign_cost": round(campaign_cost, 2),
        "net_benefit": round(net_benefit, 2),
        "roi": round(roi, 2),
    }

    report = classification_report(y_test, pred_best, target_names=["Retained", "Churned"])

    out = {
        "n_rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "results": results,
        "best_model": best_name,
        "best_metrics": results[best_name],
        "feature_importance_model": fi_model_name,
        "top_features": fi.round(4).to_dict(),
        "business": business,
        "classification_report": report,
    }
    with open("figures/metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\nBest model:", best_name, results[best_name])
    print("Net benefit (test set): $%.0f  ROI: %.0fx" % (net_benefit, roi))
    print("Wrote figures/metrics.json")


if __name__ == "__main__":
    main()
