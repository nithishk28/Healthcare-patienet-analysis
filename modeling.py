"""
Healthcare Patient Analytics — ML Modeling Module
==================================================
Risk stratification (3-class): Low / Medium / High
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.1)


def preprocess(df: pd.DataFrame):
    df = df.copy()
    df["risk_tier"] = pd.cut(
        df["readmission_risk"],
        bins=[0, 0.2, 0.5, 1.01],
        labels=["Low", "Medium", "High"]
    )
    cat_cols = ["age_group", "gender", "region", "department", "treatment_type", "visit_type"]
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    feature_cols = cat_cols + ["length_of_stay_days", "treatment_cost", "recovery_score"]
    X = df[feature_cols]
    y = df["risk_tier"]
    return X, y, feature_cols


def train_models(X, y, feature_cols):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42,
            class_weight="balanced", n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
        test_acc = (y_pred == y_test).mean()
        results[name] = {"model": model, "y_test": y_test, "y_pred": y_pred,
                         "test_acc": test_acc, "cv_acc": cv_acc}
        print(f"  {name:25s} | Test Acc={test_acc:.4f}  CV Acc={cv_acc:.4f}")

    best_name = max(results, key=lambda k: results[k]["cv_acc"])
    print(f"\n  Best model: {best_name}")

    rf = results["Random Forest"]["model"]
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    return results, importances, best_name


def plot_results(results, importances, best_name):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    fig.suptitle("Risk Tier Classification: Low / Medium / High", fontsize=15, fontweight="bold")

    names = list(results.keys())
    test_accs = [results[n]["test_acc"] for n in names]
    cv_accs   = [results[n]["cv_acc"]   for n in names]
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w/2, test_accs, w, label="Test Acc",  color="#2C7BB6", alpha=0.85)
    axes[0].bar(x + w/2, cv_accs,   w, label="CV Acc",    color="#D9534F", alpha=0.85)
    axes[0].axhline(1/3, color="gray", linestyle="--", lw=1.2, label="Random baseline")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=12, ha="right")
    axes[0].set_ylim(0, 1); axes[0].set_title("Model Accuracy Comparison")
    axes[0].set_ylabel("Accuracy"); axes[0].legend()

    best = results[best_name]
    cm = confusion_matrix(best["y_test"], best["y_pred"], labels=["Low", "Medium", "High"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Low", "Medium", "High"])
    disp.plot(ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title(f"Confusion Matrix — {best_name}")

    sns.barplot(x=importances.values, y=importances.index, palette="viridis", ax=axes[2])
    axes[2].set_title("Feature Importance\n(Random Forest)"); axes[2].set(xlabel="Importance", ylabel="Feature")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/06_classification_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 06_classification_results.png")


def plot_risk_profiles(df_orig):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Risk Profile Across Patient Segments", fontsize=15, fontweight="bold")

    palette = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
    df = df_orig.copy()
    df["risk_tier"] = pd.cut(df["readmission_risk"], bins=[0, 0.2, 0.5, 1.01],
                             labels=["Low", "Medium", "High"])

    for ax, col in zip(axes.flat, ["age_group", "department", "treatment_type", "region"]):
        ct = df.groupby([col, "risk_tier"]).size().reset_index(name="count")
        total = ct.groupby(col)["count"].transform("sum")
        ct["pct"] = ct["count"] / total * 100
        sns.barplot(data=ct, x=col, y="pct", hue="risk_tier",
                    hue_order=["Low", "Medium", "High"], palette=palette, ax=ax)
        ax.set_title(f"Risk Tier by {col.replace('_', ' ').title()}")
        ax.set_ylabel("% of Patients"); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15); ax.legend(title="Risk Tier", fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/07_risk_profiles.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 07_risk_profiles.png")


if __name__ == "__main__":
    from analysis import load_data

    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "healthcare_patient_analytics.csv")
    df = load_data(DATA_PATH)

    print("\nRisk Tier Classification (Low / Medium / High)")
    X, y, feature_cols = preprocess(df)
    results, importances, best_name = train_models(X, y, feature_cols)
    plot_results(results, importances, best_name)
    plot_risk_profiles(df)
    print("\nModeling complete.")
