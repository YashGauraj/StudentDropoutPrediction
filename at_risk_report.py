import re
import numpy as np
import pandas as pd
from sklearn.model_selection import (StratifiedGroupKFold, cross_val_predict,
                                     train_test_split)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from smote_setup import make_pipe, feature_view, SMOTE_VARIANT
print("Balancing method:", SMOTE_VARIANT)

# ---- ONLY EDIT THIS PART ----
DATASETS = [
    {"name": "UCI Portugal", "college": "Portuguese polytechnic (UCI dataset)",
     "file": "dataset.csv", "sep": ",", "target": "Target", "positive": "Dropout",
     "exclude_rows": ["Enrolled"], "score_rows": ["Enrolled"],
     "drop_cols": [], "group_col": None, "raw_info": None,
     "unit": "course units",
     "periods": {"1st": "1st semester", "2nd": "2nd semester"},
     "status": "Current student (outcome unknown)",
     # integer-coded categories the model treats as plain numbers: skip as reasons
     "skip_kw": ["course", "application", "marital", "occupation",
                 "qualification", "nacionality", "nationality"]},
    {"name": "OULAD", "college": "Open University, UK (OULAD)",
     "file": "oulad_uci_style.csv", "sep": ",", "target": "Target",
     "positive": "Dropout", "exclude_rows": [], "score_rows": [],
     "drop_cols": [], "group_col": "id_student", "raw_info": "studentInfo.csv",
     "unit": "assessments",
     "periods": {"1st": "days 1-120", "2nd": "days 121-240"},
     "status": "Past student (outcome known, scored out-of-fold)",
     "skip_kw": []},
]
MAX_ROWS = 8000       # OULAD sample size; None = all rows (very slow)
N_REASONS = 2        # reasons listed per student
MIN_POINTS = 5        # list students at "Average" or above; 0 = list everyone
WEIGHTS = {"Logistic Regression": 3, "Decision Tree": 3,
           "Random Forest": 2, "XGBoost": 2, "KNN": 1, "Naive Bayes": 1}
# UCI degree-course codes (check against the dataset documentation)
UCI_COURSES = {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
               8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
               9085: "Veterinary Nursing", 9119: "Informatics Engineering",
               9130: "Equinculture", 9147: "Management", 9238: "Social Service",
               9254: "Tourism", 9500: "Nursing", 9556: "Oral Hygiene",
               9670: "Advertising and Marketing Management",
               9773: "Journalism and Communication", 9853: "Basic Education",
               9991: "Management (evening)"}
# -----------------------------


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


def fmt(v):
    try:
        f = float(v)
        return f"{f:.0f}" if f == int(f) else f"{f:.1f}"
    except Exception:
        return str(v)


def category(col):
    c = col.lower()
    if "curricular" in c: return "Academic results"
    if any(k in c for k in ["tuition", "debtor", "scholarship", "(imd)"]): return "Fees / finance"
    if c == "course": return "Course / subject"
    if "attempt" in c: return "Academic history"
    return "Background / profile"


def topic(col):
    """Two columns on the same topic (e.g. 'passed' in both semesters) count as one reason."""
    m = re.match(r"Curricular units (1st|2nd) sem \((.+)\)", col)
    return "curricular " + m.group(2) if m else col


def course_label(ds, v):
    if ds["name"] == "UCI Portugal":
        try:
            return UCI_COURSES.get(int(float(v)), f"code {fmt(v)}")
        except Exception:
            return str(v)
    return str(v)


def describe(col, row, ds, crate):
    unit, per = ds["unit"], ds["periods"]
    m = re.match(r"Curricular units (1st|2nd) sem \((.+)\)", col)
    if m:
        sem, kind = m.groups()
        p, lab = f"Curricular units {sem} sem", per[sem]
        g = lambda k: row.get(f"{p} ({k})")
        e, ev, a, gr, w = (g("enrolled"), g("evaluated"), g("approved"),
                           g("grade"), g("without evaluations"))
        if kind == "approved": return f"{lab}: passed only {fmt(a)} of {fmt(e)} {unit}"
        if kind == "evaluated": return f"{lab}: only {fmt(ev)} of {fmt(e)} {unit} were assessed"
        if kind == "grade": return f"{lab}: average grade only {fmt(gr)}"
        if kind == "without evaluations": return f"{lab}: {fmt(w)} {unit} never assessed"
        if kind == "enrolled": return f"{lab}: enrolled in {fmt(e)} {unit}"
    v, cl = row[col], col.lower()
    try:
        if "tuition" in cl and float(v) == 0: return "Tuition fees not up to date"
        if "debtor" in cl and float(v) == 1: return "Has unpaid debt to the institution"
        if "scholarship" in cl and float(v) == 0: return "No scholarship"
    except Exception:
        pass
    if "(imd)" in cl:
        # OULAD has no fee data; IMD (area deprivation) is the closest finance signal
        if pd.isna(v) or str(v) in ("?", "nan"):
            return "Area deprivation (IMD) not recorded"
        return f"Area deprivation (IMD) band {v}, a proxy for finances (0-10% = most deprived)"
    if col == "Course":
        r = crate.get(v) if crate is not None else None
        extra = f" ({r:.0%} of its students drop out in this data)" if r is not None else ""
        return f"Course {course_label(ds, v)}{extra}"
    return f"{col}: {fmt(v)}"


def oulad_details(keys):
    """Missed and low-scoring assignments from the raw OULAD files."""
    ass = pd.read_csv("assessments.csv")
    ass = ass[ass["date"].notna() & (ass["date"] <= 240)]
    sa = pd.read_csv("studentAssessment.csv")
    sa = sa[sa["is_banked"] == 0][["id_assessment", "id_student", "score"]]
    r = keys.copy()
    r["row_id"] = r.index
    m = r.merge(ass, on=["code_module", "code_presentation"])
    m = m.merge(sa, on=["id_assessment", "id_student"], how="left", indicator=True)
    lab = m["assessment_type"] + " due day " + m["date"].astype(int).astype(str)
    w = m["weight"].fillna(0)
    m["label"] = np.where(w > 0, lab + " (" + w.round(0).astype(int).astype(str)
                          + "% of grade)", lab)
    out = {}
    for rid, g in m.groupby("row_id"):
        missed = g[g["_merge"] == "left_only"]
        low = g[(g["_merge"] == "both") & (g["score"] < 40)]
        parts = [f"Submitted {len(g) - len(missed)} of {len(g)} assessments in first 240 days"]
        if len(missed):
            ls = list(missed["label"])
            more = f" and {len(ls) - 4} more" if len(ls) > 4 else ""
            parts.append("Missed: " + "; ".join(ls[:4]) + more)
        if len(low):
            parts.append("Low scores (<40): " + "; ".join(
                f"{a} scored {fmt(s)}" for a, s in zip(low["label"][:3], low["score"][:3])))
        out[rid] = " | ".join(parts)
    return out


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
all_out = []

for d in DATASETS:
    try:
        df0 = pd.read_csv(d["file"], sep=d["sep"])
    except FileNotFoundError:
        print("Skipping", d["name"], "- file not found:", d["file"])
        continue
    df = df0.dropna(subset=[d["target"]])
    t = df[d["target"]].astype(str)
    unknown = df[t.isin(d["score_rows"])]
    known = df[~t.isin(d["exclude_rows"]) & ~t.isin(d["score_rows"])]

    gc = d["group_col"]
    if gc and gc not in df.columns:
        print(f"  WARNING: '{gc}' not in {d['file']}; re-run build_oulad.py")
        gc = None
    groups = known[gc] if gc else pd.Series(known.index, index=known.index)
    drop = [d["target"]] + d["drop_cols"] + ([gc] if gc else [])
    y = (known[d["target"]].astype(str) == d["positive"]).astype(int)
    X = known.drop(columns=drop, errors="ignore")
    Xu = unknown.drop(columns=drop, errors="ignore")
    if MAX_ROWS and len(X) > MAX_ROWS:
        X, _, y, _, groups, _ = train_test_split(
            X, y, groups, train_size=MAX_ROWS, stratify=y, random_state=42)
        print(f"{d['name']}: using a stratified sample of {len(X)} rows")
    print(f"\n===== {d['name']}: {len(X)} known, {len(Xu)} to score =====")

    # ---- risk level from the 6-model weighted vote ----
    probs = {}
    if len(Xu) > 0:
        Xs, idx, actual = Xu, Xu.index, pd.Series("unknown", index=Xu.index)
        for name, clf in base_models():
            print("  Fitting", name, "...")
            probs[name] = make_pipe(clf, X).fit(X, y).predict_proba(Xu)[:, 1]
    else:
        Xs, idx = X, X.index
        actual = y.map({1: "Dropped out", 0: "Did not drop out"})
        for name, clf in base_models():
            print("  Cross-validating", name, "...")
            probs[name] = cross_val_predict(make_pipe(clf, X), X, y, cv=cv,
                                            groups=groups,
                                            method="predict_proba")[:, 1]
    votes = {n: (p >= 0.5).astype(int) for n, p in probs.items()}
    res = pd.DataFrame({
        "points": sum(votes[n] * w for n, w in WEIGHTS.items()),
        "models_flagging": sum(votes.values()),
        "avg_probability": np.mean(list(probs.values()), axis=0).round(3)}, index=idx)
    res = res[res["points"] >= MIN_POINTS]
    sel = res.index
    Xsel = Xs.loc[sel]

    # ---- reasons from Logistic Regression contributions (coef x scaled value) ----
    lr_pipe = make_pipe(LogisticRegression(max_iter=2000), X).fit(X, y)
    clf = lr_pipe.named_steps["clf"]
    cols = list(X.columns)

    def orig(n):
        n = n.split("__", 1)[1]
        ms = [c for c in cols if n == c or n.startswith(c + "_")]
        return max(ms, key=len) if ms else n

    Z, names = feature_view(lr_pipe, Xsel)
    contrib = pd.DataFrame(Z * clf.coef_[0],
                           columns=[orig(n) for n in names],
                           index=sel).T.groupby(level=0).sum().T
    keep = [c for c in contrib.columns
            if not any(k in c.lower() for k in d["skip_kw"])]
    contrib = contrib[keep]

    crate = y.groupby(X["Course"]).mean() if "Course" in X.columns else None

    # ---- assignment-level details (OULAD only) ----
    details = {}
    if d["raw_info"]:
        try:
            raw = pd.read_csv(d["raw_info"])
            ok = (len(raw) == len(df0) and
                  (raw["id_student"].values == df0["id_student"].values).all() and
                  (raw["code_module"].values == df0["Course"].values).all())
            if ok:
                keys = pd.DataFrame({"id_student": df0["id_student"],
                                     "code_module": df0["Course"],
                                     "code_presentation": raw["code_presentation"]},
                                    index=df0.index)
                details = oulad_details(keys.loc[sel])
                pres = keys["code_presentation"]
            else:
                print("  WARNING: raw file does not line up with the processed file; "
                      "skipping assignment details")
        except FileNotFoundError as e:
            print("  WARNING: missing file for assignment details:", e)

    for rid in sel:
        s = contrib.loc[rid]
        picked, texts, seen_topics = [], [], set()
        for c in s[s > 0].sort_values(ascending=False).index:
            txt = describe(c, Xsel.loc[rid], d, crate)
            if topic(c) in seen_topics or txt in texts:
                continue                     # no repeated reasons
            seen_topics.add(topic(c)); picked.append(c); texts.append(txt)
            if len(texts) == N_REASONS:
                break
        texts += [""] * (N_REASONS - len(texts))
        subj = (course_label(d, Xsel.loc[rid, "Course"])
                if "Course" in Xsel.columns else "n/a")
        if d["name"] == "OULAD" and details:
            subj = f"{subj} ({pres.loc[rid]})"
        r = res.loc[rid]
        all_out.append({
            "college": d["college"],
            "student_ref": (df0.loc[rid, gc] if gc else rid),
            "status": d["status"],
            "course_subject": subj,
            "course_dropout_rate": (round(float(crate.get(Xsel.loc[rid, "Course"])), 3)
                                    if crate is not None and
                                    Xsel.loc[rid, "Course"] in crate.index else ""),
            "risk_level": level_name(int(r["points"])),
            "points_of_12": int(r["points"]),
            "models_flagging_of_6": int(r["models_flagging"]),
            "avg_probability": r["avg_probability"],
            "main_reason": texts[0],
            "main_reason_type": category(picked[0]) if picked else "",
            "reason_2": texts[1],
            "assignment_details": details.get(rid, "Not available in this dataset "
                                              "(only semester totals)"),
            "actual_outcome": actual.loc[rid],
        })

out = pd.DataFrame(all_out)
out = out.sort_values(["college", "points_of_12", "avg_probability"],
                      ascending=[True, False, False])
out.to_csv("at_risk_both_colleges.csv", index=False)
print("\n", out.groupby(["college", "risk_level"]).size())
print("\nSaved at_risk_both_colleges.csv with", len(out), "students")