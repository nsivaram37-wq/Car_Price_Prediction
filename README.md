# 🚗 Indian Pre-Owned Car Price Prediction (`Car_Price_Prediction`)

An end-to-end Machine Learning pipeline and interactive Streamlit web application built to predict fair resale prices for pre-owned vehicles in the Indian automotive market[cite: 1].

---

## 🌟 Key Features

* **Modular Data Cleaning & Feature Engineering (`preprocessing.py`):**
  * Parses numeric values embedded inside text strings (e.g., `"1197 cc"`, `"82 bhp"`, `"45,000 km"`).
  * Reconciles `Age of car` and `manufacture_year` to prevent multicollinearity.
  * Normalizes ownership tiers (`First`, `Second`, `Third`, `Fourth & Above`) and engineers domain signals (`Km_Per_Year`, `Power_Per_CC`).
* **Leakage-Free Modeling & Benchmarking (`train_pipeline.py`):**
  * Wraps preprocessing and regression inside `TransformedTargetRegressor` (`log1p` / `expm1`) to stabilize right-skewed price distributions.
  * Benchmarks **Ridge Regression**, **Random Forest**, **XGBoost**, and **LightGBM** via 5-Fold Cross-Validation across **RMSE**, **MAE**, and **$R^2$**.
  * Tunes hyperparameters via `RandomizedSearchCV` and exports self-contained `.joblib` artifacts.
* **Interactive Streamlit Web App (`app.py`):**
  * **Single Car Valuation:** Cascading `Maker` $\rightarrow$ `Model` dropdowns with dynamic **$\pm 5\%$ Fair Market Valuation Banding**[cite: 3, 4].
  * **Batch CSV Scoring:** Upload `Cap_Test_Data_2025.csv` for bulk inference and download formatted `(ID, Price)` predictions[cite: 2, 3, 5].
  * **Visual Insights Dashboard:** Interactive depreciation trends by vehicle age, mileage, and ownership tier[cite: 3].

---

## 📂 Repository Structure

```text
Car_Price_Prediction/
├── Cap_Training_Data_2025.csv     # Historical labeled training dataset
├── Cap_Test_Data_2025.csv         # Unlabeled test dataset for evaluation
├── Cap_Sample_Submission_2025.csv # Required submission schema (ID, Price)
├── preprocessing.py               # Custom Scikit-Learn transformer for cleaning & feature engineering
├── train_pipeline.py              # Component 1A: EDA, 5-Fold CV benchmarking, tuning & model export
├── app.py                         # Component 1B: Interactive Streamlit web application
├── .gitignore                     # Git ignore rules
└── README.md                      # Project documentation
```[cite: 1, 2, 3, 5]

---

## ⚙️ Local Setup & Installation (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone [https://github.com/nsivaram37-wq/Car_Price_Prediction.git](https://github.com/nsivaram37-wq/Car_Price_Prediction.git)
   cd Car_Price_Prediction