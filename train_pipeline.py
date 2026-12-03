"""
train_pipeline.py
-----------------
Component 1A: Fast, Windows-Safe Exploratory Data Analysis, Leakage-Free Preprocessing,
Cross-Validation Benchmarking, Hyperparameter Tuning, and Artifact Export.
"""

import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from preprocessing import CarDataCleaner

# ==============================================================================
# 1. DATASET LOADING
# ==============================================================================
start_total = time.time()
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110

train_df = pd.read_csv("Cap_Training_Data_2025.csv")
test_df = pd.read_csv("Cap_Test_Data_2025.csv")
sample_sub = pd.read_csv("Cap_Sample_Submission_2025.csv")

print(f"Train Shape : {train_df.shape[0]:,} rows x {train_df.shape[1]} cols")
print(f"Test Shape  : {test_df.shape[0]:,} rows x {test_df.shape[1]} cols")


# ==============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA) & DATA QUALITY AUDIT
# ==============================================================================
audit_df = pd.DataFrame({
    "Dtype": train_df.dtypes,
    "Missing_Count": train_df.isnull().sum(),
    "Missing_Pct (%)": (train_df.isnull().sum() / len(train_df) * 100).round(2),
    "Unique_Values": train_df.nunique(),
})
print("\n--- Missing Value & Cardinality Audit ---")
print(audit_df.sort_values(by="Missing_Pct (%)", ascending=False))

# Plot 1: Target Skewness & Outlier Spread
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
sns.histplot(train_df["Price"], bins=50, kde=True, ax=axes[0], color="#2b5c8f")
axes[0].set_title("Raw Resale Price Distribution (Right-Skewed)")
axes[0].set_xlabel("Price (INR)")

sns.histplot(np.log1p(train_df["Price"]), bins=50, kde=True, ax=axes[1], color="#2e8b57")
axes[1].set_title("Log1p(Price) Distribution (Normalized)")
axes[1].set_xlabel("log(1 + Price)")

sns.boxplot(x=train_df["Price"], ax=axes[2], color="#d95f02")
axes[2].set_title("Price Outlier Spread")
axes[2].set_xlabel("Price (INR)")

plt.tight_layout()
plt.savefig("eda_price_distributions.png", bbox_inches="tight")
plt.close()

# Plot 2: Numeric Feature Correlation Heatmap
numeric_cols = train_df.select_dtypes(include=[np.number]).columns
plt.figure(figsize=(10, 6))
sns.heatmap(
    train_df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0
)
plt.title("Correlation Matrix of Raw Numeric Features")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("\n[OK] Saved EDA charts: 'eda_price_distributions.png' & 'eda_correlation_heatmap.png'")


# ==============================================================================
# 3. LEAKAGE-FREE PREPROCESSING PIPELINE & CV BENCHMARKING
# ==============================================================================
q_low, q_high = train_df["Price"].quantile([0.005, 0.995])
train_filtered = train_df[
    (train_df["Price"] >= q_low) & (train_df["Price"] <= q_high)
].copy()

X = train_filtered.drop(columns=["Price"])
y = train_filtered["Price"]
print(f"[OK] Training samples after 0.5% tail filtering: {len(X):,}")

numeric_features = [
    "Distance",
    "Age of car",
    "engine_displacement",
    "engine_power",
    "Vroom Audit Rating",
    "door_count",
    "seat_count",
    "Km_Per_Year",
    "Power_Per_CC",
]
ordinal_features = ["Owner Type"]
nominal_features = [
    "Maker",
    "model",
    "Location",
    "body_type",
    "transmission",
    "fuel_type",
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "ord",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[["First", "Second", "Third", "Fourth & Above"]],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]),
            ordinal_features,
        ),
        (
            "nom",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            nominal_features,
        ),
    ],
    remainder="drop",
)


def build_pipeline(regressor) -> TransformedTargetRegressor:
    inner = Pipeline([
        ("cleaner", CarDataCleaner()),
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])
    return TransformedTargetRegressor(
        regressor=inner, func=np.log1p, inverse_func=np.expm1
    )


# Use n_jobs=4 inside models and n_jobs=1 on cross_validate to avoid Windows deadlocks
models = {
    "Ridge Regression (Baseline)": Ridge(alpha=10.0),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=80, max_depth=14, random_state=42, n_jobs=4
    ),
    "XGBoost Regressor": XGBRegressor(
        n_estimators=250,
        learning_rate=0.06,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
    ),
    "LightGBM Regressor": LGBMRegressor(
        n_estimators=250,
        learning_rate=0.06,
        num_leaves=31,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    ),
}

cv = KFold(n_splits=3, shuffle=True, random_state=42)
scoring = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}

print("\nRunning 3-Fold Cross-Validation across candidate models...")
results = []
for name, reg in models.items():
    t0 = time.time()
    pipe = build_pipeline(reg)
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
    elapsed = time.time() - t0
    print(f"  -> Finished {name} in {elapsed:.1f}s")
    results.append({
        "Model": name,
        "CV RMSE (INR)": round(-scores["test_rmse"].mean(), 2),
        "CV MAE (INR)": round(-scores["test_mae"].mean(), 2),
        "CV R2 Score": round(scores["test_r2"].mean(), 4),
    })

results_df = pd.DataFrame(results).sort_values(by="CV RMSE (INR)")
print("\n--- Cross-Validation Benchmark Results ---")
print(results_df.to_string(index=False))


# ==============================================================================
# 4. HYPERPARAMETER TUNING, ARTIFACT SERIALIZATION & SUBMISSION EXPORT
# ==============================================================================
print("\nTuning XGBoost hyperparameters...")
t_tune = time.time()
base_xgb = build_pipeline(XGBRegressor(random_state=42, n_jobs=4))

param_dist = {
    "regressor__regressor__n_estimators": [250, 400, 550],
    "regressor__regressor__learning_rate": [0.04, 0.06, 0.08],
    "regressor__regressor__max_depth": [5, 6, 8],
    "regressor__regressor__subsample": [0.8, 0.9],
    "regressor__regressor__colsample_bytree": [0.75, 0.9],
}

search = RandomizedSearchCV(
    estimator=base_xgb,
    param_distributions=param_dist,
    n_iter=6,
    scoring="neg_root_mean_squared_error",
    cv=3,
    random_state=42,
    n_jobs=1,
    verbose=1,
)
search.fit(X, y)

best_model = search.best_estimator_
print(f"\n[OK] Tuning finished in {time.time() - t_tune:.1f}s")
print(f"Best Tuned CV RMSE : ₹{-search.best_score_:,.2f}")
print("Best Hyperparameters:", search.best_params_)

# Save fitted pipeline & metadata for Streamlit
joblib.dump(best_model, "car_price_pipeline.joblib")

cleaned_ref = CarDataCleaner().fit_transform(X)
cleaned_ref["Price"] = y.values

app_metadata = {
    "maker_models": cleaned_ref.groupby("Maker")["model"].unique().apply(list).to_dict(),
    "locations": sorted(cleaned_ref["Location"].unique().tolist()),
    "fuel_types": sorted(cleaned_ref["fuel_type"].unique().tolist()),
    "body_types": sorted(cleaned_ref["body_type"].unique().tolist()),
    "transmissions": sorted(cleaned_ref["transmission"].unique().tolist()),
    "sample_stats": cleaned_ref[
        ["Age of car", "Distance", "Owner Type", "Maker", "Price"]
    ],
}
joblib.dump(app_metadata, "app_metadata.joblib")
print("[OK] Saved 'car_price_pipeline.joblib' and 'app_metadata.joblib'")

# Generate test predictions matching Cap_Sample_Submission_2025.csv
test_preds = np.clip(best_model.predict(test_df), a_min=25000, a_max=None)
submission = pd.DataFrame({
    "ID": test_df["ID"],
    "Price": np.round(test_preds, 2),
})
submission.to_csv("submission.csv", index=False)

assert list(submission.columns) == list(sample_sub.columns), "Column mismatch!"
assert len(submission) == len(test_df), "Row count mismatch!"
assert submission["Price"].isnull().sum() == 0, "NaN predictions detected!"
print(f"[OK] Generated 'submission.csv' successfully in {time.time() - start_total:.1f}s total!")
print(submission.head())