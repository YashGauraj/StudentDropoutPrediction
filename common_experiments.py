import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipe
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier


DATASETS = [
    {"name": "UCI Portugal", "file": "dataset.csv", "sep": ",",
     "target": "Target", "positive": "Dropout",
     "exclude_rows": ["Enrolled"], "drop_cols": []},
    {"name": "OULAD", "file": "oulad_uci_style.csv", "sep": ",",
     "target": "Target", "positive": "Dropout",
     "exclude_rows": [], "drop_cols": []},
]
REPEATS = 1             
STACK_MAX_ROWS = 8000   
# -----------------------------

scoring = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=42)


def load(d):
    df = pd.read_csv(d["file"], sep=d["sep"])
    df = df.dropna(subset=[d["target"]])
    df = df[~df[d["target"]].astype(str).isin(d["exclude_rows"])]
    y = (df[d["target"]].astype(str) == d["positive"]).astype(int)
    X = df.drop(columns=[d["target"]] + d["drop_cols"], errors="ignore")
    return X, y


def make_prep(X):
    num = X.select_dtypes("number").columns
    cat = X.select_dtypes(exclude="number").columns
    return ColumnTransformer([
        ("n", SkPipe([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler())]), num),
        ("c", SkPipe([("i", SimpleImputer(strategy="most_frequent")),
                      ("o", OneHotEncoder(handle_unknown="ignore",
                                          sparse_output=False))]), cat),
    ])


def run_cv(clf, X, y):
    pipe = Pipeline([("prep", make_prep(X)), ("smote", SMOTE(random_state=42)),
                     ("clf", clf)])
    return cross_validate(pipe, X, y, cv=cv, scoring=scoring)


stack_rows, early_rows = [], []

for d in DATASETS:
    try:
        X, y = load(d)
    except FileNotFoundError:
        print("Skipping", d["name"], "- file not found:", d["file"])
        continue
    print(f"\n===== {d['name']}: {len(X)} rows, dropout rate {y.mean():.1%} =====")

    # STACKING vs LOGISTIC REGRESSION
    Xs, ys = X, y
    if STACK_MAX_ROWS and len(X) > STACK_MAX_ROWS:
        Xs, _, ys, _ = train_test_split(X, y, train_size=STACK_MAX_ROWS,
                                        stratify=y, random_state=42)
        print(f"Stacking uses a stratified sample of {len(Xs)} rows")

    lr = LogisticRegression(max_iter=2000)
    stack = StackingClassifier(
        estimators=[("lr", LogisticRegression(max_iter=2000)),
                    ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
                    ("xgb", XGBClassifier(n_estimators=200, learning_rate=0.1,
                                          eval_metric="logloss"))],
        final_estimator=LogisticRegression(max_iter=2000), cv=5)

    fold_recall = {}
    for name, clf in {"Logistic Regression": lr, "Stacking (LR+RF+XGB)": stack}.items():
        print("  Running", name, "...")
        r = run_cv(clf, Xs, ys)
        fold_recall[name] = r["test_recall"]
        stack_rows.append({"dataset": d["name"], "rows_used": len(Xs), "model": name,
                           **{m: round(r[f"test_{m}"].mean(), 3) for m in scoring}})
    a, b = fold_recall.values()
    try:
        p = wilcoxon(a, b).pvalue
    except ValueError:
        p = float("nan")
    print(f"  Wilcoxon p-value (LR vs Stacking, fold recall): {p:.3f}")
    stack_rows[-1]["wilcoxon_p"] = round(p, 3)

 
stack_df = pd.DataFrame(stack_rows)
print("\n=== STACKING vs LR ===\n", stack_df.to_string(index=False))
stack_df.to_csv("stacking_both_datasets.csv", index=False)
print("\nSaved stacking_both_datasets.csv")