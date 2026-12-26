import pandas as pd
from sklearn.model_selection import (StratifiedGroupKFold, cross_val_predict,
                                     train_test_split)
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             roc_auc_score, balanced_accuracy_score)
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
CUTOFFS = {"Ensemble: High or above (>=10 pts)": 10,
           "Ensemble: Above Average or above (>=8 pts)": 8,
           "Ensemble: Average or above (>=5 pts)": 5}
# -----------------------------

ORDER = ["Very High", "High", "Above Average", "Average",
         "Below Average", "Low", "Very Low"]


def level_name(p):
    if p == 12: return "Very High"
    if p >= 10: return "High"
    if p >= 8:  return "Above Average"
    if p >= 5:  return "Average"
    if p >= 3:  return "Below Average"
    if p >= 1:  return "Low"
    return "Very Low"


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


def scores(y, pred, score):
    return {"recall": round(recall_score(y, pred), 3),
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred), 3),
            "roc_auc": round(roc_auc_score(y, score), 3),
            "balanced_accuracy": round(balanced_accuracy_score(y, pred), 3)}


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
rows, val_rows = [], []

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
        print(f"  WARNING: group column '{gc}' not found in {d['file']}. "
              "Re-run build_oulad.py. Falling back to row-level splitting.")
        gc = None
    groups = (df[gc] if gc else pd.Series(range(len(df)), index=df.index))
    drop = [d["target"]] + d["drop_cols"] + ([gc] if gc else [])

    y = (df[d["target"]].astype(str) == d["positive"]).astype(int)
    X_all = df.drop(columns=drop, errors="ignore")

    if MAX_ROWS and len(X_all) > MAX_ROWS:
        X_all, _, y, _, groups, _ = train_test_split(
            X_all, y, groups, train_size=MAX_ROWS, stratify=y, random_state=42)
        print(f"{d['name']}: using a stratified sample of {len(X_all)} rows")
    print(f"\n===== {d['name']}: {len(X_all)} rows ({groups.nunique()} unique people), "
          f"dropout rate {y.mean():.1%} =====")

    sem1 = [c for c in X_all.columns if "1st sem" in c.lower()]
    sem2 = [c for c in X_all.columns if "2nd sem" in c.lower()]
    base = [c for c in X_all.columns if c not in sem1 + sem2]
    if not sem1 or not sem2:
        print("  No '1st sem'/'2nd sem' columns, skipping.")
        continue
    stages = {"Stage 1: enrollment only": base,
              "Stage 2: + 1st semester": base + sem1,
              "Stage 3: + 1st and 2nd semester": base + sem1 + sem2}
    yv = y.values

    for sname, cols in stages.items():
        X = X_all[cols]
        print(f"\n  --- {sname} ({len(cols)} columns) ---")
        probs = {}
        for name, clf in base_models():
            print("    Cross-validating", name, "...")
            probs[name] = cross_val_predict(make_pipe(clf, X), X, y, cv=cv,
                                            groups=groups,
                                            method="predict_proba")[:, 1]
        votes = {n: (p >= 0.5).astype(int) for n, p in probs.items()}
        points = sum(votes[n] * w for n, w in WEIGHTS.items())

        lr = "Logistic Regression"
        rows.append({"dataset": d["name"], "stage": sname, "model": lr + " (baseline)",
                     **scores(yv, votes[lr], probs[lr])})
        for label, c in CUTOFFS.items():
            rows.append({"dataset": d["name"], "stage": sname, "model": label,
                         **scores(yv, (points >= c).astype(int), points)})

        chk = pd.DataFrame({"points": points, "dropped": yv})
        chk["risk_level"] = chk["points"].map(level_name)
        summ = (chk.groupby("risk_level")
                   .agg(students=("dropped", "size"),
                        actual_dropout_rate=("dropped", "mean"))
                   .reindex(ORDER))
        summ["students"] = summ["students"].fillna(0).astype(int)
        summ["actual_dropout_rate"] = summ["actual_dropout_rate"].round(3)
        print(summ.to_string())
        summ = summ.reset_index()
        summ.insert(0, "stage", sname)
        summ.insert(0, "dataset", d["name"])
        val_rows.append(summ)

res = pd.DataFrame(rows)
print("\n", res.to_string(index=False))
res.to_csv("early_ensemble_results.csv", index=False)
pd.concat(val_rows).to_csv("early_ensemble_validation.csv", index=False)
print("\nSaved early_ensemble_results.csv and early_ensemble_validation.csv")