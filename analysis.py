"""
Healthcare Patient Analytics — Core Analysis Module
====================================================
Exploratory Data Analysis + Feature Engineering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

# ── Styling ────────────────────────────────────────────────────────────────────
PALETTE     = "Set2"
BG_COLOR    = "#F7F9FC"
ACCENT      = "#2C7BB6"
TITLE_SIZE  = 14
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.1)
plt.rcParams.update({"figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR})


# ── Data Loading ───────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["visit_date"])
    df["month"]        = df["visit_date"].dt.to_period("M")
    df["month_name"]   = df["visit_date"].dt.strftime("%b %Y")
    df["day_of_week"]  = df["visit_date"].dt.day_name()
    df["high_risk"]    = (df["readmission_risk"] >= 0.5).astype(int)
    return df


# ── EDA helpers ────────────────────────────────────────────────────────────────
def plot_patient_demographics(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Patient Demographics Overview", fontsize=16, fontweight="bold", y=1.01)

    # Age group distribution
    age_counts = df["age_group"].value_counts().reset_index()
    age_counts.columns = ["age_group", "count"]
    sns.barplot(data=age_counts, x="age_group", y="count", palette=PALETTE, ax=axes[0, 0])
    axes[0, 0].set_title("Patients by Age Group")
    axes[0, 0].set(xlabel="Age Group", ylabel="Patient Count")

    # Gender split
    gender_pct = df["gender"].value_counts(normalize=True) * 100
    axes[0, 1].pie(gender_pct.values, labels=gender_pct.index, autopct="%1.1f%%",
                   colors=sns.color_palette(PALETTE, 2), startangle=90,
                   wedgeprops=dict(edgecolor="white", linewidth=2))
    axes[0, 1].set_title("Gender Distribution")

    # Region
    region_counts = df["region"].value_counts().reset_index()
    region_counts.columns = ["region", "count"]
    sns.barplot(data=region_counts, x="region", y="count", palette="Blues_d", ax=axes[1, 0])
    axes[1, 0].set_title("Patients by Region")
    axes[1, 0].set(xlabel="Region", ylabel="Patient Count")

    # Visit type
    vtype_counts = df["visit_type"].value_counts().reset_index()
    vtype_counts.columns = ["visit_type", "count"]
    sns.barplot(data=vtype_counts, x="visit_type", y="count", palette="Set1", ax=axes[1, 1])
    axes[1, 1].set_title("Visit Type Breakdown")
    axes[1, 1].set(xlabel="Visit Type", ylabel="Count")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_patient_demographics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅  Saved: 01_patient_demographics.png")


def plot_treatment_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Treatment Analysis", fontsize=16, fontweight="bold")

    # Avg cost by treatment type
    cost_df = df.groupby("treatment_type")["treatment_cost"].mean().sort_values(ascending=False).reset_index()
    sns.barplot(data=cost_df, x="treatment_type", y="treatment_cost", palette="viridis", ax=axes[0])
    axes[0].set_title("Avg Treatment Cost by Type")
    axes[0].set(xlabel="Treatment", ylabel="Avg Cost ($)")
    axes[0].tick_params(axis="x", rotation=15)

    # Length of stay by department
    sns.boxplot(data=df, x="department", y="length_of_stay_days", palette=PALETTE, ax=axes[1])
    axes[1].set_title("Length of Stay by Department")
    axes[1].set(xlabel="Department", ylabel="Days")
    axes[1].tick_params(axis="x", rotation=20)

    # Recovery score by treatment
    sns.violinplot(data=df, x="treatment_type", y="recovery_score", palette="muted",
                   inner="quartile", ax=axes[2])
    axes[2].set_title("Recovery Score Distribution by Treatment")
    axes[2].set(xlabel="Treatment", ylabel="Recovery Score")
    axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_treatment_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅  Saved: 02_treatment_analysis.png")


def plot_readmission_risk(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Readmission Risk Deep Dive", fontsize=16, fontweight="bold")

    # Risk distribution
    sns.histplot(df["readmission_risk"], bins=30, kde=True, color=ACCENT, ax=axes[0, 0])
    axes[0, 0].axvline(0.5, color="red", linestyle="--", label="High-risk threshold")
    axes[0, 0].set_title("Readmission Risk Distribution")
    axes[0, 0].set(xlabel="Readmission Risk", ylabel="Count")
    axes[0, 0].legend()

    # Risk by age group
    sns.boxplot(data=df, x="age_group", y="readmission_risk",
                order=["18-30", "31-45", "46-60", "60+"], palette="Reds", ax=axes[0, 1])
    axes[0, 1].axhline(0.5, color="red", linestyle="--", alpha=0.7)
    axes[0, 1].set_title("Readmission Risk by Age Group")
    axes[0, 1].set(xlabel="Age Group", ylabel="Risk Score")

    # High-risk rate by department
    risk_dept = df.groupby("department")["high_risk"].mean().sort_values(ascending=False).reset_index()
    risk_dept.columns = ["department", "high_risk_rate"]
    sns.barplot(data=risk_dept, x="department", y="high_risk_rate", palette="Reds_d", ax=axes[1, 0])
    axes[1, 0].set_title("High-Risk Rate by Department")
    axes[1, 0].set(xlabel="Department", ylabel="Proportion High-Risk")
    axes[1, 0].tick_params(axis="x", rotation=20)

    # Risk vs recovery score scatter
    sample = df.sample(500, random_state=42)
    sc = axes[1, 1].scatter(sample["recovery_score"], sample["readmission_risk"],
                             c=sample["high_risk"], cmap="RdYlGn_r", alpha=0.6, edgecolors="none")
    axes[1, 1].set_title("Recovery Score vs Readmission Risk")
    axes[1, 1].set(xlabel="Recovery Score", ylabel="Readmission Risk")
    plt.colorbar(sc, ax=axes[1, 1], label="High Risk")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_readmission_risk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅  Saved: 03_readmission_risk.png")


def plot_cost_insights(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Cost & Stay Insights", fontsize=16, fontweight="bold")

    # Cost heatmap: department × visit type
    pivot = df.pivot_table(values="treatment_cost", index="department",
                           columns="visit_type", aggfunc="mean")
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=axes[0],
                linewidths=0.5, cbar_kws={"label": "Avg Cost ($)"})
    axes[0].set_title("Avg Treatment Cost\n(Department × Visit Type)")
    axes[0].set(xlabel="Visit Type", ylabel="Department")

    # Cost vs length of stay
    sns.scatterplot(data=df.sample(800, random_state=1), x="length_of_stay_days",
                    y="treatment_cost", hue="treatment_type", palette=PALETTE,
                    alpha=0.7, ax=axes[1])
    axes[1].set_title("Treatment Cost vs Length of Stay")
    axes[1].set(xlabel="Length of Stay (Days)", ylabel="Treatment Cost ($)")
    axes[1].legend(title="Treatment", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_cost_insights.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅  Saved: 04_cost_insights.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_cols = ["length_of_stay_days", "treatment_cost", "recovery_score", "readmission_risk"]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".3f", cmap="coolwarm",
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix — Numeric Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/05_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅  Saved: 05_correlation_heatmap.png")


def generate_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame({
        "Total Patients":        [df["patient_id"].nunique()],
        "Date Range":            [f"{df['visit_date'].min().date()} → {df['visit_date'].max().date()}"],
        "Avg Treatment Cost":    [f"${df['treatment_cost'].mean():,.2f}"],
        "Avg Length of Stay":    [f"{df['length_of_stay_days'].mean():.2f} days"],
        "Avg Recovery Score":    [f"{df['recovery_score'].mean():.1f}/100"],
        "High-Risk Patients (%)": [f"{df['high_risk'].mean()*100:.1f}%"],
        "Emergency Visits (%)":  [f"{(df['visit_type']=='Emergency').mean()*100:.1f}%"],
    }).T.rename(columns={0: "Value"})
    return summary


if __name__ == "__main__":
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "healthcare_patient_analytics.csv")
    print("📂 Loading data …")
    df = load_data(DATA_PATH)

    print("\n📊 Dataset Summary")
    print(generate_summary_stats(df).to_string())

    print("\n🖼  Generating visualizations …")
    plot_patient_demographics(df)
    plot_treatment_analysis(df)
    plot_readmission_risk(df)
    plot_cost_insights(df)
    plot_correlation_heatmap(df)

    print(f"\n✅  All charts saved to: {OUTPUT_DIR}/")
