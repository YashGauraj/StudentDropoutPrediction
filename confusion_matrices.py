import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (StratifiedGroupKFold, cross_val_predict,
                                     train_test_split)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from smote_setup import make_pipe, SMOTE_VARIANT
print("Balancing method:", SMOTE_VARIANT)

# ---- ONLY EDIT THIS PART ----
DATASETS = [
    {"name": "UCI Portugal", "file": "dataset.csv", "sep": ",",
     "target": "Target", "positive": "Dropout",
     "exclude_rows": ["Enrolled"], "drop_cols": [], "group_col": None},
    {"name": "OULAD", "file": "oulad_uci_style.csv", "sep": ",",
     "target": "Target", "positive": "Dropout",
     "exclude_rows": [], "drop_cols": [], "group_col": "id_student"},
]
MAX_ROWS = 8000
WEIGHTS = {"Logistic Regression": 3, "Decision Tree": 3,
           "Random Forest": 2, "XGBoost": 2, "KNN": 1, "Naive Bayes": 1}
ENSEMBLE_CUTOFF = 5      # points needed to count as "flagged" (5 = Average or above)
# -----------------------------

# Very Low is left out: "Very Low or above" would flag every student
LEVELS = [("Very High", 12), ("High", 10), ("Above Average", 8), ("Average", 5),
          ("Below Average", 3), ("Low", 1)]


def counts(tp, fn, fp, tn):
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall": round(tp / (tp + fn), 3),
            "precision": round(tp / (tp + fp), 3) if tp + fp else 0}


def draw(panels, ncols, title, file):
    nrows = len(panels) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)
    for ax, (name, m) in zip(axes.flat, panels):
        ax.imshow(m, cmap="Blues")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1], ["Flagged", "Not flagged"])
        ax.set_yticks([0, 1], ["Dropped out", "Stayed"])
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13,
                    color="white" if v > m.max() / 2 else "black")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(file, dpi=150)
    plt.close(fig)



def base_models():
    return [
        ("Logistic Regression", LogisticRegression(max_iter=2000)),
        ("Naive Bayes", GaussianNB()),
        ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ("KNN", KNeighborsClassifier(n_neighbors=10)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42)),
        ("XGBoost", XGBClassifier(n_estimators=200, learning_rate=0.1,
                                  eval_metric="logloss")),
    ]


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
level_rows, ens_rows = [], []

for d in DATASETS:
    try:
        df = pd.read_csv(d["file"], sep=d["sep"])
    except FileNotFoundError:
        print("Skipping", d["name"], "- file not found:", d["file"])
        continue
    df = df.dropna(subset=[d["target"]])
    df = df[~df[d["target"]].astype(str).isin(d["exclude_rows"])]
    gc = d["group_col"]
    if gc and gc not in df.columns:
        print(f"  WARNING: '{gc}' not found; using row-level splits")
        gc = None
    groups = df[gc] if gc else pd.Series(range(len(df)), index=df.index)
    y = (df[d["target"]].astype(str) == d["positive"]).astype(int)
    X = df.drop(columns=[d["target"]] + d["drop_cols"] + ([gc] if gc else []),
                errors="ignore")
    if MAX_ROWS and len(X) > MAX_ROWS:
        X, _, y, _, groups, _ = train_test_split(
            X, y, groups, train_size=MAX_ROWS, stratify=y, random_state=42)
    print(f"\n===== {d['name']}: {len(X)} students =====")

    votes = {}
    for name, clf in base_models():
        print("  Cross-validating", name, "...")
        p = cross_val_predict(make_pipe(clf, X), X, y, cv=cv, groups=groups,
                              method="predict_proba")[:, 1]
        votes[name] = (p >= 0.5).astype(int)
    points = sum(votes[n] * w for n, w in WEIGHTS.items())
    yv = y.values

    # ---- Part 1: one matrix per risk level ("this level or above" = flagged) ----
    panels = []
    for level, low in LEVELS:
        tn, fp, fn, tp = confusion_matrix(yv, (points >= low).astype(int), labels=[0, 1]).ravel()
        level_rows.append({"dataset": d["name"], "flag_from": level,
                           **counts(tp, fn, fp, tn)})
        panels.append((f"{level} or above", np.array([[tp, fn], [fp, tn]])))
    tag = d["name"].replace(" ", "_")
    draw(panels, 2, f"{d['name']}: by risk level", f"confusion_levels_{tag}.png")

    # ---- Part 2: the ensemble model on its own ----
    tn, fp, fn, tp = confusion_matrix(
        yv, (points >= ENSEMBLE_CUTOFF).astype(int), labels=[0, 1]).ravel()
    ens_rows.append({"dataset": d["name"], **counts(tp, fn, fp, tn)})
    draw([(f"Ensemble (>= {ENSEMBLE_CUTOFF} pts)", np.array([[tp, fn], [fp, tn]]))], 1,
         d["name"], f"confusion_ensemble_{tag}.png")

if not ens_rows:
    raise SystemExit("No data found. Run this from the folder that holds the CSV files.")
for title, data, file in (("Risk levels", level_rows, "confusion_levels.csv"),
                          ("Ensemble", ens_rows, "confusion_ensemble.csv")):
    res = pd.DataFrame(data)
    print(f"\n{title}:\n", res.to_string(index=False))
    res.to_csv(file, index=False)
print("\nSaved the two CSV files and the PNG pictures")