"""
Titanic Feature Engineering Pipeline Experiments
- 데이터: Kaggle Titanic train.csv (891 rows)
- 실행: python titanic_fe_pipeline.py  (같은 폴더에 titanic.csv 필요)
- 결과: results/*.csv, figures/*.png, results/summary.json
"""
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder, StandardScaler,
                                   MinMaxScaler, RobustScaler, FunctionTransformer)
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     GridSearchCV, StratifiedKFold, train_test_split)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# ---------------------------------------------------------------- STEP 01
df_raw = pd.read_csv("titanic.csv")
print("shape:", df_raw.shape)
print(df_raw.dtypes)

# ---------------------------------------------------------------- STEP 02 (EDA)
eda = {}
eda["shape"] = list(df_raw.shape)
eda["missing_pct"] = (df_raw.isna().mean() * 100).round(2).to_dict()
eda["target_dist"] = df_raw["Survived"].value_counts().to_dict()
eda["target_ratio"] = df_raw["Survived"].value_counts(normalize=True).round(4).to_dict()

num_cols_eda = ["Age", "Fare", "SibSp", "Parch", "Pclass"]
outl = {}
for c in ["Age", "Fare", "SibSp", "Parch"]:
    s = df_raw[c].dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((s < lo) | (s > hi)).sum())
    outl[c] = {"lower": round(lo, 2), "upper": round(hi, 2), "n_outliers": n,
               "pct": round(n / len(s) * 100, 2), "skew": round(float(s.skew()), 2)}
eda["outliers_iqr"] = outl
eda["describe"] = df_raw[["Age", "Fare", "SibSp", "Parch"]].describe().round(2).to_dict()
eda["surv_by_sex"] = df_raw.groupby("Sex")["Survived"].mean().round(4).to_dict()
eda["surv_by_pclass"] = df_raw.groupby("Pclass")["Survived"].mean().round(4).to_dict()
eda["surv_by_embarked"] = df_raw.groupby("Embarked")["Survived"].mean().round(4).to_dict()
eda["surv_by_sex_pclass"] = (df_raw.groupby(["Sex", "Pclass"])["Survived"].mean().round(4)
                             .rename(lambda x: x).reset_index()
                             .assign(k=lambda d: d["Sex"] + "_" + d["Pclass"].astype(str))
                             .set_index("k")["Survived"].to_dict())
eda["age_missing_surv"] = df_raw.groupby(df_raw["Age"].isna())["Survived"].mean().round(4).to_dict()
corr = df_raw[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].corr()
eda["corr_with_survived"] = corr["Survived"].round(4).to_dict()
eda["corr_pclass_fare"] = round(float(corr.loc["Pclass", "Fare"]), 4)
eda["corr_sibsp_parch"] = round(float(corr.loc["SibSp", "Parch"]), 4)
eda["age_by_pclass_median"] = df_raw.groupby("Pclass")["Age"].median().to_dict()

# figures
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, ["Age", "Fare", "SibSp"]):
    sns.histplot(df_raw[c].dropna(), bins=30, kde=True, ax=a); a.set_title(f"Histogram: {c}")
plt.tight_layout(); plt.savefig("figures/01_hist.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, ["Age", "Fare", "Parch"]):
    sns.boxplot(y=df_raw[c], ax=a); a.set_title(f"Boxplot: {c}")
plt.tight_layout(); plt.savefig("figures/02_box.png", dpi=120); plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap"); plt.tight_layout(); plt.savefig("figures/03_heatmap.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(16, 4))
sns.countplot(x="Survived", data=df_raw, ax=ax[0]); ax[0].set_title("Target")
sns.barplot(x="Sex", y="Survived", data=df_raw, ax=ax[1]); ax[1].set_title("Survival by Sex")
sns.barplot(x="Pclass", y="Survived", data=df_raw, ax=ax[2]); ax[2].set_title("Survival by Pclass")
sns.barplot(x="Embarked", y="Survived", data=df_raw, ax=ax[3]); ax[3].set_title("Survival by Embarked")
plt.tight_layout(); plt.savefig("figures/04_count_bar.png", dpi=120); plt.close()

plt.figure(figsize=(6, 4))
(df_raw.isna().mean() * 100).sort_values(ascending=False).head(5).plot.bar()
plt.ylabel("Missing %"); plt.title("Missing ratio"); plt.tight_layout()
plt.savefig("figures/05_missing.png", dpi=120); plt.close()

# ---------------------------------------------------------------- STEP 03-4 파생 변수
def add_features(d):
    d = d.copy()
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
    title = d["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common = ["Mr", "Mrs", "Miss", "Master"]
    d["Title"] = title.where(title.isin(common), "Rare")
    d["AgeGroup"] = pd.cut(d["Age"], bins=[0, 12, 18, 35, 60, 120],
                           labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]).astype(object)
    d["AgeGroup"] = d["AgeGroup"].fillna("Unknown")
    d["Deck"] = d["Cabin"].str[0].fillna("U")
    return d

df = add_features(df_raw)
y = df["Survived"].values

BASE_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
BASE_CAT = ["Sex", "Embarked"]
FE_NUM = ["FamilySize", "IsAlone", "FarePerPerson"]
FE_CAT = ["Title", "AgeGroup", "Deck"]

SCALERS = {"none": "passthrough", "standard": StandardScaler(),
           "minmax": MinMaxScaler(), "robust": RobustScaler()}

def make_cat_encoder(kind):
    if kind == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

def build_preprocessor(impute, enc, scale, fe):
    num = BASE_NUM + (FE_NUM if fe else [])
    cat = BASE_CAT + (FE_CAT if fe else [])
    num_pipe = Pipeline([("imp", SimpleImputer(strategy=impute)),
                         ("sc", SCALERS[scale])])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("enc", make_cat_encoder(enc))])
    return ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])

def get_model(name):
    if name == "LogReg":
        return LogisticRegression(max_iter=2000, random_state=SEED)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=4,
                             eval_metric="logloss", random_state=SEED, n_jobs=1, verbosity=0)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15,
                              random_state=SEED, n_jobs=1, verbose=-1)

MODELS = ["LogReg", "RandomForest", "XGBoost", "LightGBM"]

def build_pipeline(model, impute, enc, scale, fe, topn=None):
    steps = [("prep", build_preprocessor(impute, enc, scale, fe))]
    if topn:
        sel = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
                              threshold=-np.inf, max_features=topn)
        steps.append(("sel", sel))
    steps.append(("clf", get_model(model)))
    return Pipeline(steps)

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
SCORING = {"acc": "accuracy", "prec": "precision", "rec": "recall", "f1": "f1", "auc": "roc_auc"}

def evaluate(pipe, X, y_, label, model):
    r = cross_validate(pipe, X, y_, cv=CV, scoring=SCORING, return_train_score=True, n_jobs=1)
    out = {"label": label, "model": model}
    for k in SCORING:
        out[k] = r[f"test_{k}"].mean()
        out[k + "_sd"] = r[f"test_{k}"].std()
    out["train_acc"] = r["train_acc"].mean()
    out["gap"] = out["train_acc"] - out["acc"]
    return out

rows = []

# ---------------------------------------------------------------- Base (전처리 없음)
# 수치형 5개 컬럼만 사용, 결측 그대로, 인코딩/스케일/선택 없음.
# LogReg는 NaN을 받지 못하므로 N/A. RF/XGB/LGBM은 NaN을 자체 처리.
X_base = df[BASE_NUM]
for m in MODELS:
    if m == "LogReg":
        rows.append({"label": "Base", "model": m, **{k: np.nan for k in list(SCORING) + [k + "_sd" for k in SCORING] + ["train_acc", "gap"]}})
        continue
    rows.append(evaluate(Pipeline([("clf", get_model(m))]), X_base, y, "Base", m))

# ---------------------------------------------------------------- 필수 실험 Exp-1~3
EXPS = {
    "Exp-1": dict(impute="mean", enc="onehot", scale="standard", topn=None),
    "Exp-2": dict(impute="median", enc="label", scale="minmax", topn=10),
    "Exp-3": dict(impute="most_frequent", enc="onehot", scale="robust", topn=10),
}
X_all = df
for name, cfg in EXPS.items():
    for m in MODELS:
        p = build_pipeline(m, cfg["impute"], cfg["enc"], cfg["scale"], True, cfg["topn"])
        rows.append(evaluate(p, X_all, y, name, m))
main = pd.DataFrame(rows)
main.to_csv("results/main_experiments.csv", index=False)
print(main.round(4).to_string())

# ---------------------------------------------------------------- 단일 요인 비교 (나머지 고정)
# 기준 설정: median, onehot, standard, fe=True, 선택 없음
REF = dict(impute="median", enc="onehot", scale="standard", fe=True, topn=None)

def run_factor(factor, options):
    res = []
    for opt_name, change in options.items():
        cfg = {**REF, **change}
        for m in MODELS:
            if cfg.get("dropna"):
                d2 = df[df["Age"].notna()]
                p = build_pipeline(m, cfg["impute"], cfg["enc"], cfg["scale"], cfg["fe"], cfg["topn"])
                r = evaluate(p, d2, d2["Survived"].values, f"{factor}:{opt_name}", m)
            else:
                p = build_pipeline(m, cfg["impute"], cfg["enc"], cfg["scale"], cfg["fe"], cfg["topn"])
                r = evaluate(p, X_all, y, f"{factor}:{opt_name}", m)
            res.append(r)
    return pd.DataFrame(res)

imp_df = run_factor("impute", {"mean": {"impute": "mean"}, "median": {"impute": "median"},
                               "most_frequent": {"impute": "most_frequent"},
                               "dropna(Age, n=714)": {"dropna": True}})
enc_df = run_factor("encoding", {"label": {"enc": "label"}, "onehot": {"enc": "onehot"}})
sc_df = run_factor("scaling", {"none": {"scale": "none"}, "standard": {"scale": "standard"},
                               "minmax": {"scale": "minmax"}, "robust": {"scale": "robust"}})
fe_df = run_factor("derived_features", {"off": {"fe": False}, "on": {"fe": True}})
for n, d in [("impute", imp_df), ("encoding", enc_df), ("scaling", sc_df), ("fe", fe_df)]:
    d.to_csv(f"results/factor_{n}.csv", index=False)
    print(n); print(d[["label", "model", "acc", "f1", "auc"]].round(4).to_string())

# ---------------------------------------------------------------- 파생 변수 개별 기여 (Ablation, RF/LGBM/LogReg)
ablation = []
all_fe = FE_NUM + FE_CAT
def build_custom(model, num, cat):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    return Pipeline([("prep", prep), ("clf", get_model(model))])
groups = {"원본 변수만": ([], []),
          "+FamilySize/IsAlone": (["FamilySize", "IsAlone"], []),
          "+FarePerPerson": (["FarePerPerson"], []),
          "+Title": ([], ["Title"]),
          "+AgeGroup": ([], ["AgeGroup"]),
          "+Deck": ([], ["Deck"]),
          "전체 파생 변수": (FE_NUM, FE_CAT)}
for g, (n_extra, c_extra) in groups.items():
    for m in MODELS:
        p = build_custom(m, BASE_NUM + n_extra, BASE_CAT + c_extra)
        r = evaluate(p, X_all, y, g, m); ablation.append(r)
abl_df = pd.DataFrame(ablation); abl_df.to_csv("results/ablation_fe.csv", index=False)
print(abl_df[["label", "model", "acc", "auc"]].round(4).to_string())

# ---------------------------------------------------------------- 변수 선택 (Top-N 비교)
fs_res = []
for topn in [None, 5, 8, 10, 15, 20]:
    for m in MODELS:
        p = build_pipeline(m, "median", "onehot", "standard", True, topn)
        r = evaluate(p, X_all, y, f"top{topn}" if topn else "all", m)
        fs_res.append(r)
fs_df = pd.DataFrame(fs_res); fs_df.to_csv("results/feature_selection.csv", index=False)
print(fs_df[["label", "model", "acc", "auc", "train_acc", "gap"]].round(4).to_string())

# 전체 데이터로 RF 중요도 (보고용)
prep = build_preprocessor("median", "onehot", "standard", True)
Xt = prep.fit_transform(X_all)
fnames = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1).fit(Xt, y)
imp = pd.Series(rf.feature_importances_, index=fnames).sort_values(ascending=False)
imp.to_csv("results/rf_importance.csv")
print(imp.head(15).round(4))
plt.figure(figsize=(7, 6)); imp.head(15)[::-1].plot.barh()
plt.title("RF Feature Importance (Top 15)"); plt.tight_layout()
plt.savefig("figures/06_rf_importance.png", dpi=120); plt.close()

# SelectKBest 비교 (보조)
from sklearn.feature_selection import SelectKBest, f_classif
skb = []
for m in ["LogReg", "RandomForest"]:
    p = Pipeline([("prep", build_preprocessor("median", "onehot", "standard", True)),
                  ("sel", SelectKBest(f_classif, k=10)), ("clf", get_model(m))])
    skb.append(evaluate(p, X_all, y, "SelectKBest(k=10)", m))
pd.DataFrame(skb).to_csv("results/selectkbest.csv", index=False)
print(pd.DataFrame(skb)[["label", "model", "acc", "auc", "gap"]].round(4))

# ---------------------------------------------------------------- 전체 요인 조합 (3x2x3x2 = 36)
full = []
for impute in ["mean", "median", "most_frequent"]:
    for enc in ["onehot", "label"]:
        for scale in ["standard", "minmax", "robust"]:
            for fs in [None, 10]:
                for m in MODELS:
                    p = build_pipeline(m, impute, enc, scale, True, fs)
                    r = evaluate(p, X_all, y, f"{impute}|{enc}|{scale}|{'FS' if fs else 'noFS'}", m)
                    r.update(impute=impute, enc=enc, scale=scale, fs=bool(fs))
                    full.append(r)
full_df = pd.DataFrame(full); full_df.to_csv("results/full_grid.csv", index=False)
print(full_df.sort_values("acc", ascending=False).head(10)[["label", "model", "acc", "auc"]].round(4))

# ---------------------------------------------------------------- 가산점: GridSearchCV
best_cfg = dict(impute="median", enc="onehot", scale="standard", fe=True, topn=None)
grids = {
    "RandomForest": {"clf__n_estimators": [100, 200], "clf__max_depth": [4, 6, None],
                     "clf__min_samples_leaf": [1, 3]},
    "XGBoost": {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1]},
    "LightGBM": {"clf__n_estimators": [100, 200], "clf__num_leaves": [7, 15],
                 "clf__learning_rate": [0.05, 0.1]},
}
gs_rows = []
for m, g in grids.items():
    p = build_pipeline(m, best_cfg["impute"], best_cfg["enc"], best_cfg["scale"], True, None)
    gs = GridSearchCV(p, g, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                      scoring="roc_auc", n_jobs=1)
    gs.fit(X_all, y)
    tuned = evaluate(gs.best_estimator_, X_all, y, "tuned", m)
    default = evaluate(build_pipeline(m, best_cfg["impute"], best_cfg["enc"], best_cfg["scale"], True, None),
                       X_all, y, "default", m)
    gs_rows.append({"model": m, "best_params": str(gs.best_params_), "grid_best_auc": gs.best_score_,
                    "default_acc": default["acc"], "default_auc": default["auc"],
                    "tuned_acc": tuned["acc"], "tuned_auc": tuned["auc"]})
gs_df = pd.DataFrame(gs_rows); gs_df.to_csv("results/gridsearch.csv", index=False)
print(gs_df.to_string())

# ---------------------------------------------------------------- 가산점: SHAP (LightGBM, hold-out)
import shap
Xtr, Xte, ytr, yte = train_test_split(X_all, y, test_size=0.25, stratify=y, random_state=SEED)
prep = build_preprocessor("median", "onehot", "standard", True)
Xtr_t = prep.fit_transform(Xtr); Xte_t = prep.transform(Xte)
fn = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
lgb = get_model("LightGBM").fit(Xtr_t, ytr)
Xte_df = pd.DataFrame(Xte_t, columns=fn)
sv = shap.TreeExplainer(lgb).shap_values(Xte_df)
if isinstance(sv, list): sv = sv[1]
if sv.ndim == 3: sv = sv[:, :, 1]
shap_imp = pd.Series(np.abs(sv).mean(axis=0), index=fn).sort_values(ascending=False)
shap_imp.to_csv("results/shap_importance.csv")
print(shap_imp.head(10).round(4))
shap.summary_plot(sv, Xte_df, show=False, max_display=12)
plt.tight_layout(); plt.savefig("figures/07_shap_summary.png", dpi=120, bbox_inches="tight"); plt.close()

# 홀드아웃 성능 (참고)
hold = []
for m in MODELS:
    mdl = get_model(m).fit(Xtr_t, ytr)
    from sklearn.metrics import accuracy_score, roc_auc_score
    hold.append({"model": m, "holdout_acc": accuracy_score(yte, mdl.predict(Xte_t)),
                 "holdout_auc": roc_auc_score(yte, mdl.predict_proba(Xte_t)[:, 1])})
pd.DataFrame(hold).to_csv("results/holdout.csv", index=False)
print(pd.DataFrame(hold).round(4))

json.dump(eda, open("results/eda_summary.json", "w"), ensure_ascii=False, indent=2, default=str)
print("DONE")
