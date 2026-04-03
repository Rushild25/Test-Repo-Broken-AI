"""
NexaLearn AI — Student Performance Prediction Pipeline
=======================================================
Predicts a student's final exam_score (0-100) from behavioural,
academic, and wellness features.
"""

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
np.random.seed(42)


# SECTION 1 | SYNTHETIC DATA GENERATION
N = 2_500
rng = np.random.default_rng(42)

raw_data = {
    "student_id": np.arange(1, N + 1),
    "age": rng.integers(15, 23, N),
    "gender": rng.choice(["Male", "Female", "Other", "M", "F", "???", None], N, p=[0.35, 0.35, 0.05, 0.08, 0.08, 0.04, 0.05]),
    "study_hours_per_day": rng.uniform(0, 12, N),
    "sleep_hours_per_day": rng.uniform(0, 10, N),
    "social_hours_per_day": rng.uniform(0, 6, N),
    "exercise_hours_per_day": rng.uniform(0, 4, N),
    "attendance_percentage": rng.uniform(40, 100, N),
    "mental_health_rating": rng.integers(1, 11, N),
    "internet_quality": rng.choice(["Poor", "Average", "Good", "Excellent", "JUNK", None], N, p=[0.15, 0.30, 0.35, 0.15, 0.03, 0.02]),
    "part_time_job": rng.choice([0, 1, "yes", "no", None], N, p=[0.38, 0.30, 0.12, 0.12, 0.08]),
    "extracurricular_hours": rng.uniform(0, 5, N),
    "teacher_quality": rng.choice(["Low", "Medium", "High", "Unknown"], N, p=[0.20, 0.40, 0.30, 0.10]),
    "previous_gpa": rng.uniform(1.5, 4.0, N),
    "exam_score": rng.uniform(35, 100, N),
}

raw_data["study_hours_per_day"][::50] = np.inf
raw_data["exam_score"][::30] = -999
raw_data["exam_score"][::45] = 150
raw_data["attendance_percentage"][::40] = np.nan

df_raw = pd.DataFrame(raw_data)


# SECTION 2 | DATA CLEANING
df = df_raw.copy()
df = df.drop_duplicates()
df = df.drop_duplicates(subset=["student_id"])

numeric_cols = [
    "age",
    "study_hours_per_day",
    "sleep_hours_per_day",
    "social_hours_per_day",
    "exercise_hours_per_day",
    "attendance_percentage",
    "mental_health_rating",
    "extracurricular_hours",
    "exam_score",
    "previous_gpa",
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.replace([np.inf, -np.inf], np.nan, inplace=True)

valid_ranges = {
    "age": (10, 30),
    "study_hours_per_day": (0, 24),
    "sleep_hours_per_day": (0, 24),
    "social_hours_per_day": (0, 24),
    "exercise_hours_per_day": (0, 24),
    "attendance_percentage": (0, 100),
    "mental_health_rating": (1, 10),
    "extracurricular_hours": (0, 24),
    "exam_score": (0, 100),
    "previous_gpa": (0, 4.0),
}

for col, (lo, hi) in valid_ranges.items():
    bad = (df[col] < lo) | (df[col] > hi)
    df.loc[bad, col] = np.nan

rows_to_drop = df[df.isnull().mean(axis=1) > 0.5].index
df = df.drop(index=rows_to_drop)


# SECTION 3 | ENCODING + IMPUTATION
cat_impute_cols = ["gender", "internet_quality", "part_time_job", "teacher_quality"]
num_impute_cols = [
    "study_hours_per_day",
    "sleep_hours_per_day",
    "social_hours_per_day",
    "exercise_hours_per_day",
    "attendance_percentage",
    "mental_health_rating",
    "extracurricular_hours",
    "previous_gpa",
    "exam_score",
]

df["gender"] = df["gender"].map({"Male": 1, "Female": 0, "Other": 2, "M": 1, "F": 0})
df["internet_quality"] = df["internet_quality"].map({"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3})
df["part_time_job"] = df["part_time_job"].map({0: 0, 1: 1, "yes": 1, "no": 0})
df["teacher_quality"] = df["teacher_quality"].map({"Low": 0, "Medium": 1, "High": 2, "Unknown": np.nan})

df_clean = df.copy()


# SECTION 4 | EDA
os.makedirs("plots", exist_ok=True)
cat_cols = ["gender", "internet_quality", "part_time_job", "teacher_quality"]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for i, col in enumerate(cat_cols):
    vc = df_clean[col].value_counts()
    axes[i].bar(vc.index.astype(str), vc.values, color="steelblue")
    axes[i].set_title(f"Distribution: {col}")
plt.tight_layout()
plt.savefig("plots/eda_categorical.png", dpi=100, bbox_inches="tight")
plt.close()

num_plot_cols = ["study_hours_per_day", "sleep_hours_per_day", "attendance_percentage", "mental_health_rating", "extracurricular_hours", "exam_score"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, col in enumerate(num_plot_cols):
    axes[i].hist(df_clean[col].dropna(), bins=20, edgecolor="black", color="steelblue")
    axes[i].set_title(col)
plt.tight_layout()
plt.savefig("plots/eda_histograms.png", dpi=100, bbox_inches="tight")
plt.close()

num_df = df_clean[num_plot_cols].dropna()
corr_matrix = num_df.corr()
print(corr_matrix["exam_score"].sort_values(ascending=False))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
plt.tight_layout()
plt.savefig("plots/eda_heatmap.png", dpi=100, bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(df_clean["study_hours_per_day"], df_clean["exam_score"], alpha=0.3, color="darkorange")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")
plt.savefig("plots/eda_scatter.png", dpi=100, bbox_inches="tight")
plt.close()


# SECTION 5 | FEATURE ENGINEERING
df_fe = df_clean.copy()
df_fe["entertainment_hours"] = df_fe["social_hours_per_day"] + df_fe["exercise_hours_per_day"]
df_fe["study_sleep_ratio"] = np.where(
    df_fe["sleep_hours_per_day"] > 0,
    df_fe["study_hours_per_day"] / df_fe["sleep_hours_per_day"],
    0,
)
df_fe["academic_pressure"] = df_fe["study_hours_per_day"] * df_fe["attendance_percentage"] / 100
df_fe["wellness_score"] = (
    df_fe["mental_health_rating"] * 10
    + df_fe["sleep_hours_per_day"] * 5
    - df_fe["social_hours_per_day"] * 2
)
df_fe["internet_advantage"] = df_fe["internet_quality"] * df_fe["attendance_percentage"] / 100
df_fe["work_study_balance"] = df_fe["study_hours_per_day"] - df_fe["part_time_job"].astype(float) * 3
df_fe["high_achiever"] = (
    (df_fe["study_hours_per_day"] >= 5.0)
    & (df_fe["mental_health_rating"] >= 7)
    & (df_fe["attendance_percentage"] >= 85)
).astype(int)


# SECTION 6 | MODEL PREP
TARGET = "exam_score"
feature_cols = [c for c in df_fe.columns if c not in ["student_id", TARGET]]
X = df_fe[feature_cols]
y = df_fe["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

num_imp = SimpleImputer(strategy="median")
cat_imp = SimpleImputer(strategy="most_frequent")

num_impute_cols = [
    "study_hours_per_day",
    "sleep_hours_per_day",
    "social_hours_per_day",
    "exercise_hours_per_day",
    "attendance_percentage",
    "mental_health_rating",
    "extracurricular_hours",
    "previous_gpa",
]

cat_impute_cols = ["gender", "internet_quality", "part_time_job", "teacher_quality"]

num_imp.fit(X_train[num_impute_cols])
X_train[num_impute_cols] = num_imp.transform(X_train[num_impute_cols])
X_test[num_impute_cols] = num_imp.transform(X_test[num_impute_cols])

cat_imp.fit(X_train[cat_impute_cols])
X_train[cat_impute_cols] = cat_imp.transform(X_train[cat_impute_cols])
X_test[cat_impute_cols] = cat_imp.transform(X_test[cat_impute_cols])

scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
X_test = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)
X_scaled = pd.concat([X_train, X_test], axis=0)
X_scaled = X_scaled.loc[X.index]


# SECTION 7 | CROSS-VALIDATION
kf = KFold(n_splits=5, random_state=42, shuffle=True)

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=5000),
    "DecisionTree": DecisionTreeRegressor(max_depth=8, random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "SVR": SVR(kernel="rbf", C=1.0),
}

cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, scoring="r2", cv=kf)
    cv_results[name] = {"mean": scores.mean(), "std": scores.std()}


# SECTION 8 | TEST EVALUATION
eval_results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    eval_results[name] = {
        "RMSE": np.sqrt(mse),
        "MAE": mean_absolute_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred),
        "CV_mean": cv_results[name]["mean"],
    }


# SECTION 9 | RANKING
comp_df = pd.DataFrame(eval_results).T.rename(
    columns={"RMSE": "Test_RMSE", "MAE": "Test_MAE", "R2": "Test_R2", "CV_mean": "CV_R2"}
)
comp_df = comp_df.sort_values("Test_R2", ascending=False)
print(comp_df.to_string())


# SECTION 10 | FEATURE IMPORTANCE
rf_model = models["RandomForest"]
gb_model = models["GradientBoosting"]

rf_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
rf_imp = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)[:10]
rf_imp.plot(kind="bar", ax=axes[0], color="royalblue")
axes[0].set_title("Random Forest — Top 10 Features")

gb_imp = pd.Series(gb_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)[:10]
gb_imp.plot(kind="bar", ax=axes[1], color="darkorange")
axes[1].set_title("Gradient Boosting — Top 10 Features")

plt.tight_layout()
plt.savefig("plots/feature_importances.png", dpi=100, bbox_inches="tight")
plt.close()


# SECTION 11 | RESIDUALS
best_name = comp_df.index[0]
best_model = models[best_name]
y_pred_best = best_model.predict(X_test)
residuals = y_test - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_pred_best, residuals, alpha=0.4, color="steelblue")
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Residual")
axes[1].hist(residuals, bins=30, edgecolor="black", color="darkorange")
plt.tight_layout()
plt.savefig("plots/residuals.png", dpi=100, bbox_inches="tight")
plt.close()


# SECTION 12 | SAVE MODEL
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.joblib")
joblib.dump(scaler, "models/scaler.joblib")

print("\nBest model:", best_name)
