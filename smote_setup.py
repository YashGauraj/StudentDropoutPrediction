from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipe
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, SMOTENC
from imblearn.combine import SMOTETomek

# Change this one line to switch: "No SMOTE", "SMOTE", "Borderline-SMOTE",
# "SMOTE-Tomek", "ADASYN" or "SMOTE-NC"
SMOTE_VARIANT = "SMOTE-NC"

# UCI columns that are category codes stored as numbers (only SMOTE-NC needs this)
CODES = ["Marital status", "Application mode", "Course", "Daytime/evening attendance",
         "Previous qualification", "Nacionality", "Mother's qualification",
         "Father's qualification", "Mother's occupation", "Father's occupation",
         "Displaced", "Educational special needs", "Debtor", "Tuition fees up to date",
         "Gender", "Scholarship holder", "International"]

def onehot():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def make_pipe(clf, X, variant=None):
    variant = variant or SMOTE_VARIANT
    num = list(X.select_dtypes("number").columns)
    text = [c for c in X.columns if c not in num]
    if variant == "SMOTE-NC":
        cat = [c for c in X.columns if c in text or c in CODES]
        cont = [c for c in X.columns if c not in cat]
        if cat and cont:
            first = ColumnTransformer([
                ("n", SimpleImputer(strategy="median"), cont),
                ("c", SkPipe([("i", SimpleImputer(strategy="most_frequent")),
                              ("o", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                   unknown_value=-1))]), cat)])
            order = cont + cat
            scale = [i for i, c in enumerate(order) if c in num]
            hot = [i for i, c in enumerate(order) if c in text]
            after = ColumnTransformer([("s", StandardScaler(), scale), ("h", onehot(), hot)])
            smote = SMOTENC(categorical_features=list(range(len(cont), len(order))),
                            random_state=42)
            pipe = Pipeline([("first", first), ("smote", smote), ("after", after), ("clf", clf)])
            pipe.feature_info = (order, scale, hot)
            return pipe
        variant = "SMOTE"  # no category/number mix, so use plain SMOTE
    prep = ColumnTransformer([
        ("n", SkPipe([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("c", SkPipe([("i", SimpleImputer(strategy="most_frequent")), ("o", onehot())]), text)])
    sampler = {"No SMOTE": "passthrough", "SMOTE": SMOTE(random_state=42),
               "Borderline-SMOTE": BorderlineSMOTE(random_state=42),
               "SMOTE-Tomek": SMOTETomek(random_state=42),
               "ADASYN": ADASYN(random_state=42)}[variant]
    return Pipeline([("prep", prep), ("smote", sampler), ("clf", clf)])


def feature_view(pipe, X):
    """Scaled/encoded feature matrix and names ('n__Col', 'c__Col_value') for a fitted
    pipeline from make_pipe. Used to explain a fitted Logistic Regression."""
    steps = pipe.named_steps
    if "prep" in steps:
        t = steps["prep"]
        return t.transform(X), list(t.get_feature_names_out())
    order, scale, hot = pipe.feature_info
    Z = steps["first"].transform(X)
    names = ["s__" + order[i] for i in scale]
    if hot:
        enc = steps["after"].named_transformers_["h"]
        names += ["h__" + n for n in enc.get_feature_names_out([order[i] for i in hot])]
    return steps["after"].transform(Z), names