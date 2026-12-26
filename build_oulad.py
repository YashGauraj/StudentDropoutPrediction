import pandas as pd

P1_END, P2_END = 120, 240      # "1st semester" = days 1-120, "2nd semester" = days 121-240
PASS_MARK = 40

info = pd.read_csv("studentInfo.csv")
reg = pd.read_csv("studentRegistration.csv")
ass = pd.read_csv("assessments.csv")
sa = pd.read_csv("studentAssessment.csv")

keys = ["code_module", "code_presentation", "id_student"]
mp = ["code_module", "code_presentation"]

# Base table: demographics + registration day (known at enrollment)
df = info.merge(reg[keys + ["date_registration"]], on=keys, how="left")

# Assessments with a due date, and each student's own submissions
ass = ass[ass["date"].notna()]
sa = sa[sa["is_banked"] == 0].merge(
    ass[["id_assessment", "code_module", "code_presentation", "date"]], on="id_assessment")
sa = sa.merge(info[keys], on=["id_student"] + mp)

def add_period(df, lo, hi, tag):
    due = (ass[(ass["date"] > lo) & (ass["date"] <= hi)]
           .groupby(mp).size().rename("due").reset_index())
    s = sa[(sa["date"] > lo) & (sa["date"] <= hi) & (sa["date_submitted"] <= hi)]
    agg = (s.groupby(keys)
             .agg(evaluated=("id_assessment", "count"),
                  approved=("score", lambda x: (x >= PASS_MARK).sum()),
                  grade=("score", "mean"))
             .reset_index())
    df = df.merge(due, on=mp, how="left").merge(agg, on=keys, how="left")
    for c in ["due", "evaluated", "approved", "grade"]:
        df[c] = df[c].fillna(0)
    df["without"] = (df["due"] - df["evaluated"]).clip(lower=0)
    p = f"Curricular units {tag} sem"
    df = df.rename(columns={
        "due": f"{p} (enrolled)", "evaluated": f"{p} (evaluated)",
        "approved": f"{p} (approved)", "grade": f"{p} (grade)",
        "without": f"{p} (without evaluations)"})
    return df

df = add_period(df, 0, P1_END, "1st")
df = add_period(df, P1_END, P2_END, "2nd")

# Target in the same style as the UCI file
df["Target"] = df["final_result"].map(
    {"Withdrawn": "Dropout", "Pass": "Graduate", "Distinction": "Graduate", "Fail": "Fail"})

df = df.rename(columns={
    "gender": "Gender", "age_band": "Age band", "highest_education": "Previous qualification",
    "region": "Region", "imd_band": "Socioeconomic band (IMD)", "disability": "Disability",
    "code_module": "Course", "num_of_prev_attempts": "Previous attempts",
    "studied_credits": "Studied credits", "date_registration": "Registration day"})

df = df.drop(columns=["final_result", "code_presentation"])
df.to_csv("oulad_uci_style.csv", index=False)
print("Rows:", len(df), "| Columns:", df.shape[1])
print(df["Target"].value_counts())
print("Saved oulad_uci_style.csv")