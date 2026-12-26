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
    # group_col = column identifying one person (keeps their rows in the same fold)
    {"name": "UCI Portugal", "file": "dataset.csv", "sep": ",",
     "target": "Target", "positive": "Dropout",
     "exclude_rows": ["Enrolled"], "score_rows": ["Enrolled"],
     "drop_cols": [], "group_col": None},
    {"name": "OULAD", "file": "oulad_uci_style.csv", "sep": ",",
     "target": "Target", "positive": "Dropout",
     "exclude_rows": [], "score_rows": [],
     "drop_cols": [], "group_col": "id_student"},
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
all_rows = []

for d in DATASETS:
    try:
        df = pd.read_csv(d["file"], sep=d["sep"])
    except FileNotFoundError:
        print("Skipping", d["name"], "- file not found:", d["file"])
        continue
    df = df.dropna(subset=[d["target"]])
    t = df[d["target"]].astype(str)
    unknown = df[t.isin(d["score_rows"])]
    known = df[~t.isin(d["exclude_rows"]) & ~t.isin(d["score_rows"])]

    gc = d["group_col"]
    if gc and gc not in df.columns:
        print(f"  WARNING: group column '{gc}' not found in {d['file']}. "
              "Re-run build_oulad.py. Falling back to row-level splitting.")
        gc = None
    groups = (known[gc] if gc
              else pd.Series(range(len(known)), index=known.index))
    drop = [d["target"]] + d["drop_cols"] + ([gc] if gc else [])

    y = (known[d["target"]].astype(str) == d["positive"]).astype(int)
    X = known.drop(columns=drop, errors="ignore")
    Xu = unknown.drop(columns=drop, errors="ignore")

    if MAX_ROWS and len(X) > MAX_ROWS:
        X, _, y, _, groups, _ = train_test_split(
            X, y, groups, train_size=MAX_ROWS, stratify=y, random_state=42)
        print(f"{d['name']}: using a stratified sample of {len(X)} rows")
    print(f"\n===== {d['name']}: {len(X)} known students "
          f"({groups.nunique()} unique people), {len(Xu)} to score =====")
    tag = d["name"].replace(" ", "_")
    yv = y.values

    # ---- out-of-fold probabilities for each model (rows of one person stay together) ----
    probs = {}
    for name, clf in base_models():
        print("  Cross-validating", name, "...")
        probs[name] = cross_val_predict(make_pipe(clf, X), X, y, cv=cv,
                                        groups=groups,
                                        method="predict_proba")[:, 1]
    votes = {n: (p >= 0.5).astype(int) for n, p in probs.items()}
    points = sum(votes[n] * w for n, w in WEIGHTS.items())

    # ---- benchmark: 6 single models + the weighted ensemble ----
    for n in probs:
        all_rows.append({"dataset": d["name"], "model": n,
                         **scores(yv, votes[n], probs[n])})
    for label, c in CUTOFFS.items():
        all_rows.append({"dataset": d["name"], "model": label,
                         **scores(yv, (points >= c).astype(int), points)})

    # ---- validation: real dropout rate per risk level ----
    chk = pd.DataFrame({"points": points, "dropped": yv})
    chk["risk_level"] = chk["points"].map(level_name)
    summ = (chk.groupby("risk_level")
               .agg(students=("dropped", "size"), actual_dropout_rate=("dropped", "mean"))
               .reindex(ORDER))
    summ["students"] = summ["students"].fillna(0).astype(int)
    summ["actual_dropout_rate"] = summ["actual_dropout_rate"].round(3)
    print("\nRisk levels vs what really happened:\n", summ.to_string())
    summ.to_csv(f"ensemble_validation_{tag}.csv")

    # ---- risk list for students with unknown outcome ----
    if len(Xu) > 0:
        out = pd.DataFrame(index=Xu.index)
        pr = []
        for name, clf in base_models():
            pipe = make_pipe(clf, X).fit(X, y)
            p = pipe.predict_proba(Xu)[:, 1]
            out[name] = (p >= 0.5).astype(int)
            pr.append(p)
        out["models_flagging"] = out[list(WEIGHTS)].sum(axis=1)
        out["points"] = sum(out[n] * w for n, w in WEIGHTS.items())
        out["risk_level"] = out["points"].map(level_name)
        out["avg_probability"] = pd.DataFrame(pr).mean().values.round(3)
        out = out.sort_values(["points", "avg_probability"], ascending=False)
        out.index.name = "row_number"
        out.to_csv(f"ensemble_risk_list_{tag}.csv")
        print("\nScored students per level:\n", out["risk_level"].value_counts())

res = pd.DataFrame(all_rows)
print("\n", res.to_string(index=False))
res.to_csv("ensemble_results.csv", index=False)
print("\nSaved ensemble_results.csv")