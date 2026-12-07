import os
import sys
from datetime import date
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# ---------------- Configuration ----------------
DATA_FILE = "equipment_data.csv"
OUT_DIR = "output"
TODAY = pd.Timestamp(date(2026, 11, 6))
SERVICE_INTERVAL_DAYS = 180
REQUIRED_COLS = ["equipment_id", "equipment_type", "usage_hours", "last_service_date",
                 "fault_count", "temperature_C", "vibration", "availability_status"]

# Rule thresholds (limit values at which a factor scores its full weight)
WEIGHTS = {"usage": 25, "service": 25, "faults": 20, "temp": 15, "vib": 15}
LIMITS = {"usage": 2000, "service": 180, "faults": 6, "temp": 80, "vib": 2.0}


# ---------------- Unit 1/2: file handling & exceptions ----------------
def load_data(path):
    """Read and validate the CSV; exit cleanly on any problem."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        sys.exit(f"Error: '{path}' not found. Run generate_data.py first.")
    except pd.errors.EmptyDataError:
        sys.exit("Error: the CSV file is empty.")
    except Exception as exc:
        sys.exit(f"Unexpected error while reading file: {exc}")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(f"Error: missing columns {missing}")

    df["last_service_date"] = pd.to_datetime(df["last_service_date"], errors="coerce")
    for col in ["usage_hours", "fault_count", "temperature_C", "vibration"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad = df[REQUIRED_COLS].isna().any(axis=1).sum()
    if bad:
        print(f"Warning: dropping {bad} row(s) with missing/invalid values.")
        df = df.dropna(subset=REQUIRED_COLS)
    return df.reset_index(drop=True)


# ---------------- Unit 3: functions & rule-based scoring ----------------
def factor_score(value, limit, weight):
    """Scale a reading to 0..weight, capped at the limit."""
    return min(value / limit, 1.0) * weight


def risk_score(row):
    """Weighted rule-based risk score from 0 (healthy) to 100 (critical)."""
    days = (TODAY - row["last_service_date"]).days
    return round(
        factor_score(row["usage_hours"], LIMITS["usage"], WEIGHTS["usage"])
        + factor_score(days, LIMITS["service"], WEIGHTS["service"])
        + factor_score(row["fault_count"], LIMITS["faults"], WEIGHTS["faults"])
        + factor_score(row["temperature_C"], LIMITS["temp"], WEIGHTS["temp"])
        + factor_score(row["vibration"], LIMITS["vib"], WEIGHTS["vib"]), 1)


def priority_label(score):
    if score >= 60:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


# ---------------- Unit 4: Pandas processing ----------------
def build_tables(df):
    df = df.copy()
    df["days_since_service"] = (TODAY - df["last_service_date"]).dt.days
    df["risk_score"] = df.apply(risk_score, axis=1)
    df["priority"] = df["risk_score"].apply(priority_label)
    df["next_service_due"] = df["last_service_date"] + pd.Timedelta(days=SERVICE_INTERVAL_DAYS)
    df["days_to_service"] = (df["next_service_due"] - TODAY).dt.days
    ranked = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    upcoming = (df[df["days_to_service"] <= 30]
                .sort_values("days_to_service")
                [["equipment_id", "equipment_type", "next_service_due",
                  "days_to_service", "priority"]])
    return ranked, upcoming


def summary_text(ranked, upcoming):
    counts = ranked["priority"].value_counts()
    lines = [
        "PREDICTIVE MAINTENANCE DASHBOARD SUMMARY",
        f"Report date            : {TODAY.date()}",
        f"Total equipment        : {len(ranked)}",
        f"High priority          : {counts.get('High', 0)}",
        f"Medium priority        : {counts.get('Medium', 0)}",
        f"Low priority           : {counts.get('Low', 0)}",
        f"Under repair now       : {(ranked['availability_status'] == 'Under Repair').sum()}",
        f"Service overdue/due 30d: {len(upcoming)}",
        f"Average risk score     : {ranked['risk_score'].mean():.1f}",
        "",
        "Top 5 equipment needing attention:",
    ]
    for _, r in ranked.head(5).iterrows():
        lines.append(f"  {r['equipment_id']}  {r['equipment_type']:<20} "
                     f"score {r['risk_score']:>5}  ({r['priority']})")
    return "\n".join(lines)


# ---------------- Unit 4/5: plots ----------------
COLORS = {"High": "#d9534f", "Medium": "#f0ad4e", "Low": "#5cb85c"}


def make_plots(ranked, out_dir):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Campus Laboratory - Predictive Maintenance Dashboard", fontsize=16, weight="bold")

    top = ranked.head(10).iloc[::-1]
    ax[0, 0].barh(top["equipment_id"] + " " + top["equipment_type"], top["risk_score"],
                  color=[COLORS[p] for p in top["priority"]])
    ax[0, 0].set_title("Top 10 Equipment by Risk Score")
    ax[0, 0].set_xlabel("Risk score (0-100)")

    cnt = ranked["priority"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
    ax[0, 1].pie(cnt, labels=cnt.index, autopct="%1.0f%%",
                 colors=[COLORS[p] for p in cnt.index], startangle=90)
    ax[0, 1].set_title("Maintenance Priority Distribution")

    for p, grp in ranked.groupby("priority"):
        ax[1, 0].scatter(grp["usage_hours"], grp["temperature_C"], c=COLORS[p],
                         label=p, s=60, edgecolor="k", alpha=0.8)
    ax[1, 0].set_title("Usage Hours vs Temperature")
    ax[1, 0].set_xlabel("Usage hours")
    ax[1, 0].set_ylabel("Temperature (C)")
    ax[1, 0].legend(title="Priority")

    by_type = ranked.groupby("equipment_type")["risk_score"].mean().sort_values()
    ax[1, 1].barh(by_type.index, by_type.values, color="#337ab7")
    ax[1, 1].set_title("Average Risk Score by Equipment Type")
    ax[1, 1].set_xlabel("Average risk score")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(out_dir, "dashboard.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ---------------- Optional ML classification ----------------
def train_classifier(ranked, out_dir):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import train_test_split
    except ImportError:
        return "scikit-learn not installed; classification skipped."

    feats = ["usage_hours", "days_since_service", "fault_count", "temperature_C", "vibration"]
    X, y = ranked[feats], ranked["priority"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    imp = pd.Series(model.feature_importances_, index=feats).sort_values()

    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, color="#337ab7")
    ax.set_title("Feature Importance (Random Forest)")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=130)
    plt.close(fig)

    return (f"Random Forest accuracy: {accuracy_score(y_te, pred):.2f}\n"
            + classification_report(y_te, pred, zero_division=0))


# ---------------- Main ----------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data(DATA_FILE)
    ranked, upcoming = build_tables(df)

    ranked.to_csv(os.path.join(OUT_DIR, "maintenance_priority.csv"), index=False)
    upcoming.to_csv(os.path.join(OUT_DIR, "upcoming_service_list.csv"), index=False)

    summary = summary_text(ranked, upcoming)
    ml = train_classifier(ranked, OUT_DIR)
    with open(os.path.join(OUT_DIR, "dashboard_summary.txt"), "w") as f:
        f.write(summary + "\n\nOPTIONAL ML CLASSIFICATION\n" + ml + "\n")

    make_plots(ranked, OUT_DIR)
    print(summary)
    print("\nUpcoming service (next 30 days / overdue):")
    print(upcoming.head(10).to_string(index=False))
    print("\nML classification:\n" + ml)
    print(f"\nFiles saved in '{OUT_DIR}/'")


if __name__ == "__main__":
    main()
